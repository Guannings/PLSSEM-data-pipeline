# ============================================================
# TPB PLS-SEM analysis — full sample and demographic subgroups
# ============================================================
# Estimates a Theory of Planned Behavior model with PLS-SEM (R 'seminr') for
# two survey datasets, on the full sample and on 16 demographic subgroups
# (8 two-way splits), under two structural specifications:
#   - baseline : 4 constructs (AT/SN/PBC/BI), 5 structural paths
#   - withE    : adds a 5th construct E -> AT/SN/PBC/BI
# Each model is bootstrapped (5000 resamples by default).
#
# Input : synthetic_data/survey_a_clean.csv, survey_b_clean.csv
#         (produced by data_prep/generate_synthetic_data.py + clean_survey_data.py)
# Output: r_results/demographics_*.csv
#           groups             who is in each subgroup, and who was left out
#           quality            reliability, AVE, R-squared, loading / VIF /
#                              cross-loading / Fornell-Larcker checks
#           paths              coefficients, bootstrap intervals, f2, VIF
#           htmt               discriminant validity with bootstrap intervals
#           effects            direct, indirect and total effects
#           group_differences  each path compared between the two halves of
#                              every split, with a Holm correction
#         r_results/demographics_report.xlsx   the same plus an item-level sheet
#         r_results/demographics_run_info.json settings, versions, input checksums
#
# Run:  Rscript analysis/run_plssem.R      (from the repo root)
#   quick test:  PLSSEM_NBOOT=200 Rscript analysis/run_plssem.R
#   (or open in RStudio, set the working directory to the repo root, and Source)
# ============================================================

script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
here <- if (length(script_arg)) dirname(sub("^--file=", "", script_arg[1])) else "analysis"
source(file.path(here, "plssem_functions.R"))

run_and_write(SPLITS, include_full = TRUE, prefix = "demographics",
              script = "analysis/run_plssem.R")
