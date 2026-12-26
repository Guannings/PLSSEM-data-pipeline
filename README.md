# PLS-SEM Data Pipeline

An analysis pipeline for **Likert-scale survey data** built around the
**Theory of Planned Behavior (TPB)** and estimated with **Partial Least Squares
Structural Equation Modeling (PLS-SEM)**. The estimation is in R (`seminr`);
data preparation, figures and the cross-checks are in Python.

It covers the path from a raw questionnaire export to result tables: cleaning,
subgroup splitting, PLS-SEM estimation with bootstrapping, the standard
measurement checks, effect sizes and indirect effects, a test of every path
between the two halves of each split, and a path diagram drawn from the
results.

> **No data is included in this repository.** The pipeline was originally built
> for confidential survey data that is not mine to publish. To run and inspect
> the code, `data_prep/generate_synthetic_data.py` produces **synthetic data with
> the same structure** (same constructs, scale, and demographic fields) so every
> script runs end-to-end without any real responses. The tables in `results/`
> come from that synthetic data and describe no real person or population.
> The full disclaimer is at the
> [end of this page](#important-disclaimer--research--educational-use).

## What a run on the synthetic data shows

The synthetic respondents are random numbers, so nothing below says anything
about real people; in that sense the output is meaningless, as the disclaimer
says. The numbers are still worth reading for one reason: the generator builds
the answers from paths written down in its code, so the method can be marked
against values that are known in advance.

Every number in this section is read from the files in [`results/`](results/).
`tests/test_results.py` rebuilds the tables and sentences from those files and
fails if this page disagrees with them.

### 1. The strong paths come out too small

`crosscheck/recovery_simulation.py` draws 500 synthetic surveys of 600
respondents, estimates the extended model on each one as the pipeline does,
and holds the results against the paths built into the generator.

| Path | Built into the data | Average estimate | Intervals containing the built-in value | Average after the correction | Intervals containing it, after the correction |
|---|---|---|---|---|---|
| AT → PBC | 0.487 | 0.446 | 73% | 0.484 | 94% |
| SN → PBC | 0.379 | 0.346 | 82% | 0.375 | 95% |
| E → PBC | 0.216 | 0.201 | 93% | 0.218 | 95% |
| AT → BI | 0.207 | 0.208 | 94% | 0.208 | 94% |
| SN → BI | 0.207 | 0.202 | 95% | 0.206 | 94% |
| PBC → BI | 0.430 | 0.394 | 82% | 0.427 | 94% |
| E → BI | 0.155 | 0.153 | 94% | 0.157 | 95% |
| E → AT | 0.000 | 0.003 | 95% | 0.004 | 95% |
| E → SN | 0.000 | 0.004 | 94% | 0.005 | 94% |

- **The three strongest paths come out 8 to 9% too small.** The method scores
  each construct as a weighted sum of its items, and that sum still carries
  the items' noise. Noise in a score weakens the paths that leave it and
  hands part of its effect to the other predictors of the same outcome. For
  the weak direct paths into BI the two pulls roughly cancel in the table
  above. That is a property of these coefficients, not of the method: in the
  baseline model AT → BI comes out 4% too large (0.188 against 0.180).
- **More data does not close the gap.** One survey of 200,000 respondents
  gives 0.444 for AT → PBC against a built-in 0.487. The bootstrap interval
  narrows around the shrunken value, so at 600 respondents it
  contains the built-in AT → PBC in only 73% of the surveys;
  at 150 respondents, in 90%. A 95% interval is meant to manage 95%.
- **Most of that is the estimate, not the bootstrap.** Held against the value
  the method itself settles on, the intervals
  contain it 91% to 96% of the time over all sample sizes and both models, 94% on average:
  a point or so short of 95%.
- **The standard correction removes the shortfall.** Consistent PLS (Dijkstra
  and Henseler) divides out the reliability of each score. At 600 respondents
  its estimates average within 0.004 of the built-in values and its
  intervals contain them 94% to 95% of the time. The R scripts report
  the uncorrected estimates, as their first version did; the corrected ones
  appear only in this check. In small samples the correction can break down:
  at 150 respondents 0.6% of the resamples gave no usable answer,
  because a construct only weakly tied to the others was given weights of
  mixed sign.
- **False alarms are at the expected rate.** E → AT and E → SN are zero by
  construction. Over the three sample sizes their intervals
  exclude zero in 4% to 7% of the surveys (5% on average).

The baseline model leaves E out, which changes what its BI equation should
return (PBC → BI 0.484 rather than 0.430). Its rows, and the rows for 150 and
300 respondents, are in [`results/recovery.csv`](results/recovery.csv) and
show the same pattern.

### 2. Measurement checks

Full sample, extended model. Each cell is survey A / survey B.

| Construct | Cronbach's α | ρC | AVE | Lowest loading | Highest item VIF |
|---|---|---|---|---|---|
| AT | 0.923 / 0.927 | 0.934 / 0.938 | 0.540 / 0.556 | 0.703 / 0.727 | 1.97 / 2.23 |
| SN | 0.922 / 0.926 | 0.933 / 0.937 | 0.538 / 0.552 | 0.695 / 0.687 | 2.11 / 2.07 |
| PBC | 0.907 / 0.909 | 0.922 / 0.923 | 0.496 / 0.499 | 0.667 / 0.671 | 1.85 / 1.82 |
| BI | 0.924 / 0.916 | 0.935 / 0.928 | 0.545 / 0.519 | 0.721 / 0.685 | 2.03 / 1.91 |
| E | 0.936 / 0.927 | 0.944 / 0.937 | 0.566 / 0.532 | 0.733 / 0.700 | 2.31 / 1.94 |

- **Reliability is high for every construct, and PBC's AVE sits just under the
  usual 0.50 in both surveys.** 11 of the 61 items in survey A and 11 in survey B load below 0.708.
  Over all subgroup models AVE is below 0.50 in 39 of the 306 construct rows, 36 of them PBC.
  This comes from the generator, which gives PBC the narrowest spread next to
  the same item noise. It is reported as found.
- **Discriminant validity holds.** The largest HTMT in the full samples
  is 0.632 (PBC and BI, survey B), with a one-sided 95% bootstrap bound of 0.679,
  under the 0.85 limit. Over both runs (608 rows: every pair, group and model) the largest bound is 0.727.
  Every construct passes the Fornell–Larcker comparison, and no item loads
  higher on another construct than on its own.
- **The HTMT interval is not centred on the estimate for unrelated constructs.**
  In 98 of those rows the estimate lies below its own interval, all of them
  pairs among AT, SN and E, which the generator leaves unrelated. HTMT
  averages absolute correlations, and resampling pushes those up when the true
  value is near zero. The bound errs on the cautious side.
- **Collinearity is low:** the largest item VIF is 2.55 and the largest structural VIF 1.80.

### 3. Structural paths

![Path diagram of the baseline model, survey A, full sample, synthetic data](results/path_diagram.png)

Baseline model, survey A, full sample (N = 600):

| Path | β | 95% bootstrap interval | f² | Supported |
|---|---|---|---|---|
| AT → PBC | 0.405 | 0.342 to 0.469 | 0.217 | yes |
| SN → PBC | 0.327 | 0.262 to 0.394 | 0.141 | yes |
| AT → BI | 0.221 | 0.148 to 0.295 | 0.065 | yes |
| SN → BI | 0.260 | 0.197 to 0.325 | 0.096 | yes |
| PBC → BI | 0.397 | 0.326 to 0.465 | 0.193 | yes |

"Supported" means the estimate has the hypothesised positive sign and its 95%
interval lies wholly above zero. The stars in the figure come from the
bootstrap t-value instead; the two agree in every row of the committed tables.
f² is the value `seminr` reports. AT and SN also act through PBC:
the indirect effect of AT on BI is 0.161 (interval 0.125 to 0.202), on top of the direct 0.221.

### 4. Subgroup differences that are not there

In the synthetic data the demographic answers are drawn independently of
everything else, so no path truly differs between men and women, or between
any other two halves. That makes the subgroup tables a placebo test of the
comparison itself.

- Every path is compared between the two halves of each of the 8 splits, in
  both surveys. In the extended model that is 144 comparisons, of which **4 have p < 0.05**
  before any correction, where chance alone predicts about 7. After the Holm
  correction none is left: the smallest corrected p-value is 0.17. (The
  baseline model repeats five of the nine paths on the same respondents, so
  its comparisons are not counted a second time.)
- Reading two subgroup tables side by side would mislead.
  In 3 of those comparisons a path is "supported" in one half and not in
  the other, and none of them is a real difference.
- The urban split behaves the same way:
  1 of 18 comparisons is below 0.05 before the correction and none after (smallest corrected p-value 0.19).
- **The corrected comparison is blunt.** With about 300 respondents in each
  half, the standard error of a difference averages 0.07, and the correction over 72 comparisons asks for a difference of 3.4 standard errors.
  A true difference therefore has to be about 0.25 to be found half the time.
  One test builds real differences in, by scrambling one construct's answers
  for the women of one survey: differences of about 0.57 and 0.43 are found,
  and one of about 0.35 is narrowly missed, its standard error being 0.11.

## What this pipeline does not do

- **It does not test measurement invariance** (MICOM). A path that differs between two groups can come from the items working differently in the two groups, and the comparison in section 4 cannot tell the two apart.
- **It does not correct for item noise.** The reported paths are between weighted sums of items (Mode A composites). Section 1 shows how far those sit from the paths between the constructs.
- **It does not check the weights.** In a small sample a construct only weakly tied to the others can be given weights of mixed sign (section 1). The R scripts would report such a fit like any other.
- **The subgroup comparison is corrected within one script, one survey and one model**: over 8 splits in `run_plssem.R`, over the single split in `run_metro_grouping.R`. It is not corrected across scripts, surveys or models.
- **No out-of-sample prediction and no model-fit index** (PLSpredict, SRMR).
- **PBC is modelled as a mediator**: AT and SN lead to PBC, which leads to BI. The textbook TPB puts AT, SN and PBC side by side.
- **The questionnaire is hard-wired.** Construct names, item counts, paths and the codes behind every split are written into `analysis/plssem_functions.R`.
- **A subgroup needs only 50 respondents to be estimated**, which is a low bar for a model with 48 to 61 items.
- **The SAS script has not been run for this repository.** SAS is not on the test machine, and the script was last edited without it.

## What the code does

| Stage | Script | What it is for |
|-------|--------|----------------|
| 0. Test data | `data_prep/generate_synthetic_data.py` | Generates synthetic raw survey files (correlated TPB items + demographics) so the pipeline is runnable without real data. The paths between the constructs are set in this file. |
| 1. Cleaning | `data_prep/clean_survey_data.py` | Drops junk/unnamed columns and duplicate respondent rows, reports row counts, writes UTF-8 cleaned CSVs. |
| 2. Analysis | `analysis/run_plssem.R` | Estimates PLS-SEM (R `seminr`) on the full sample and 16 demographic subgroups × two structural models, with 5000-resample bootstrapping. Writes six CSV tables (groups, quality, paths, HTMT, effects, group differences), an Excel workbook that adds an item-level sheet, and a record of the run. |
| 3. Subgroup focus | `analysis/run_metro_grouping.R` | The same analysis for one specific urban-stratification grouping. |
| | `analysis/plssem_functions.R` | Shared by stages 2 and 3: the settings, the two models, the splits and the functions that build the tables. |
| 4. Second implementation | `crosscheck/pls_numpy.py` | The estimator written again in NumPy from its textbook description, sharing no code with `seminr`. The tests require its path coefficients, R² and ρA to equal the R output to six decimals. |
| 5. Recovery check | `crosscheck/recovery_simulation.py` | Draws synthetic surveys and compares the estimates with the paths built into the generator (section 1 above). |
| 6. Figures | `figures/draw_path_diagrams.py` | Draws the TPB path diagram from the paths table (β, significance stars, supported/not-supported styling). |
| Not run here | `crosscheck/descriptives_check.sas` | Recomputes group sizes, item descriptives, Cronbach's α, construct correlations, t-tests and an EFA in SAS. Only the group sizes and α have a counterpart in the R output; the rest is extra description, not a check. |

## The model

Four TPB constructs, each measured by multiple Likert items:

- **AT** — Attitude
- **SN** — Subjective Norm
- **PBC** — Perceived Behavioral Control
- **BI** — Behavioral Intention
- **E** — an optional fifth construct used in an extended model

Baseline structural model (5 paths): `AT → PBC`, `SN → PBC`, `AT → BI`,
`SN → BI`, `PBC → BI`. The extended model adds `E → AT/SN/PBC/BI`.

Each construct is estimated as a Mode A composite: a weighted sum of its items,
with weights proportional to each item's correlation with the construct's
neighbours in the path model. Every path is hypothesised to be positive.

## Expected data schema

The cleaning and analysis scripts expect one row per respondent with:

- **Indicator columns**: `AT1`–`AT12`, `SN1`–`SN12`, `PBC1`–`PBC12`,
  `BI1`–`BI12`, `E1`–`E13` — integer Likert responses (1–5).
- **Demographic columns**: `City`, `District`, `Gender`, `Education`, `Age`,
  `Income`, `Res_Year`, `Member_12`, `Member_65` — integer category codes,
  used for subgroup splitting. A respondent with a missing answer on a split
  variable is left out of both halves of that split and counted in the
  `groups` table.

`generate_synthetic_data.py` documents and produces exactly this schema.

## How to run

```bash
# 1. install Python deps
pip install -r requirements.txt

# 2. create synthetic raw data (written to ./synthetic_data/, git-ignored)
python data_prep/generate_synthetic_data.py

# 3. clean the raw files
python data_prep/clean_survey_data.py --folder synthetic_data

# 4. run the PLS-SEM analysis (requires R with 'seminr', 'openxlsx', 'jsonlite')
Rscript analysis/run_plssem.R            # about 8 minutes on 10 cores
Rscript analysis/run_metro_grouping.R    # about a minute

# 5. draw the path diagram (reads r_results/demographics_paths.csv)
python figures/draw_path_diagrams.py

# 6. the recovery check (about 3 minutes on 10 cores; writes r_results/recovery.csv)
python crosscheck/recovery_simulation.py
```

Outputs go to `r_results/` and `figures_output/`, both git-ignored. Settings
are environment variables: `PLSSEM_NBOOT` (default 5000), `PLSSEM_SEED` (42),
`PLSSEM_CORES`, `PLSSEM_DATA_DIR`, `PLSSEM_OUT_DIR`. For a quick look,
`PLSSEM_NBOOT=200 Rscript analysis/run_plssem.R` finishes in about a minute.
The committed tables were made with `PLSSEM_OUT_DIR=results` and
`--out results`. Every resample is seeded, so a rerun with the same settings
reproduces them; the tests do this for the urban split. `results/` is tracked
by git and reserved for the synthetic run: the R scripts refuse to write there
from any other data. After a deliberate change to the generator, delete the
two `*_run_info.json` files in `results/` first, rerun everything, and update
this page until the tests pass again.

The SAS script (`crosscheck/descriptives_check.sas`) is run inside SAS;
edit the path macro at the top first.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests take about three minutes with R installed. They cover the generator
and the cleaner, the second implementation, the recovery simulation, the
internal consistency of every committed table, and this page's numbers
against those tables.

Where R is installed they also:

- rerun both R scripts on freshly generated data and require the point
  estimates to equal the committed ones;
- rerun the urban split with the committed settings and require every column
  to come out the same, intervals and corrected p-values included;
- feed the functions data built to trip each check: a respondent with a
  missing answer, a significant path with the wrong sign, an item filed under
  the wrong construct, two constructs that are really one, and a difference
  between two halves that is really there.

Without R those tests are skipped. The same tests run on GitHub Actions, with
R installed, for every pull request and for `main`.

## Corrections, December 2026

The first public version of this repository said more than its code did. What
was wrong, and what it is now:

| The first version | What was actually there | Now |
|---|---|---|
| "publication-ready results" and "quality/reliability reporting" | Cronbach's α, ρC, ρA, AVE and loadings. Nothing on discriminant validity, collinearity, effect sizes or indirect effects. | HTMT with bootstrap intervals, Fornell–Larcker, cross-loadings, item and structural VIF, f², indirect and total effects. "Publication-ready" is withdrawn: see the limits above. |
| Path diagrams of the results | The real results are confidential, so the figure script drew five placeholder numbers typed into it, not what the code produced. | It draws the results of the synthetic run, and stops if there is no results table. |
| "an independent cross-validation in a second statistical tool" | A SAS script that recomputes descriptives the R scripts never produce, so there was little to compare. Nothing shows it was run on this version. | Described as what it is. The estimates themselves are checked against a second implementation in NumPy, and the tests enforce the match. |
| Subgroup tables | In four of the eight splits (city, gender and the two household-member questions) and in the urban split, a respondent with a missing answer became a blank respondent in both halves, later filled in with item averages. The urban split also put a secondary-city respondent with no district in the lower group. The synthetic data has no missing answers, so none of this showed. | Left out of both halves and counted in the `groups` table. |
| "Supported" | Any path with \|t\| > 1.96, including one with the wrong sign. | The hypothesised sign and a 95% bootstrap interval clear of zero. |
| 68 subgroup models listed side by side | No test of whether two halves differ, and no allowance for the number of comparisons. | Every path is tested between the halves of each split, with a Holm correction. Section 4 says how large a difference that can find. |
| "every script runs end-to-end" | No outputs, tests or automated run to show it. | Tables from a full run are committed in `results/`, and the tests rerun the pipeline. |
| The R scripts installed missing packages while running | | They stop and name the packages to install. |

The comparison with known answers in section 1 is new. It was the first time
the estimates were held against anything.

## Tools

Python (pandas, numpy, matplotlib) · R (`seminr`, `openxlsx`, `jsonlite`) · SAS
(`PROC CORR`, `PROC FACTOR`, `PROC TTEST`; not run here).

## License

MIT — see [LICENSE](LICENSE).

---

## Important Disclaimer — Research & Educational Use

### 1. GENERAL DISCLAIMER

The code, scripts, and documentation provided herein (collectively, the
"Software") are for informational, educational, and research-portfolio purposes
only. The author and any associated contributors (the "Authors") provide the
Software as a demonstration of data-processing and statistical-analysis
technique. Nothing in this Software constitutes professional statistical,
methodological, or research-design advice, nor a validated instrument for any
specific study. The Software is not affiliated with, endorsed by, or
representative of any university, research group, principal investigator, or
the original study for which the underlying pipeline was first developed.

### 2. NO REAL DATA — CONFIDENTIALITY

**This repository contains NO real survey data, NO respondent records, and NO
actual study results.** The original questionnaire data is confidential and is
deliberately excluded from version control. Any data produced by
`data_prep/generate_synthetic_data.py` is randomly fabricated for the sole
purpose of allowing the pipeline to run; it represents no real persons,
responses, or populations and carries no informational value.

### 3. NO VALIDITY OF RESULTS

Any output generated by running this Software — tables, coefficients,
reliability statistics, figures — derives from synthetic, fabricated data and is
illustrative only. Such output has no scientific, statistical, or substantive
meaning and must not be cited, reported, or relied upon. No representation is
made that the Software produces correct, accurate, or publication-ready results
for any real dataset.

### 4. METHODOLOGICAL RISK

PLS-SEM, exploratory factor analysis, reliability analysis, and the other
procedures implemented here rest on statistical assumptions and have
well-documented limitations. The Authors do not guarantee that the methods,
default settings, or model specifications are appropriate for any particular
dataset or research question. All statistical results require interpretation by
a qualified researcher. Users must independently verify the suitability of every
method before drawing any conclusion.

### 5. DATA ETHICS — USER RESPONSIBILITY

Any user who applies this Software to real survey or human-subjects data is
solely responsible for compliance with all applicable ethical and legal
requirements, including but not limited to institutional review board (IRB) or
ethics-committee approval, informed consent, data-protection and privacy law,
data-ownership agreements, and proper de-identification of respondents. The
Authors accept no responsibility for misuse of the Software with real data.

### 6. LIMITATION OF LIABILITY

**IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
LOSS OF DATA, LOSS OF RESEARCH OUTPUT, REPUTATIONAL HARM, OR ACADEMIC
CONSEQUENCES) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING
IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY
OF SUCH DAMAGE.**

### 7. "AS-IS" SOFTWARE WARRANTY

**THIS SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT.**

**BY USING THIS SOFTWARE, YOU AGREE TO ASSUME ALL RISKS ASSOCIATED WITH ITS USE
AND WITH ANY RESEARCH OR ANALYSIS DECISIONS YOU MAKE, RELEASING THE AUTHOR
(PARVAUX) FROM ANY LIABILITY REGARDING YOUR RESEARCH OUTCOMES, ACADEMIC
OUTCOMES, OR SYSTEM INTEGRITY.**
