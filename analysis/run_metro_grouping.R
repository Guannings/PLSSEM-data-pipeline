# ============================================================
# PLS-SEM for a single urban-stratification grouping
# ============================================================
# Splits each dataset into two groups by an urban-stratification rule and
# runs the same analysis as run_plssem.R for that split only:
#
#   high-urbanization group  = primary city (all districts)
#                            + selected high-urbanization districts of the
#                              secondary city (codes in METRO_DISTRICTS)
#   lower-urbanization group = the remaining secondary-city districts
#
# The rule, the models and the tables all live in plssem_functions.R.
#
# Input : synthetic_data/survey_a_clean.csv, survey_b_clean.csv
# Output: r_results/urban_*.csv, urban_report.xlsx, urban_run_info.json
#         (same tables as run_plssem.R)
#
# Run:  Rscript analysis/run_metro_grouping.R   (from the repo root)
# ============================================================

script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
here <- if (length(script_arg)) dirname(sub("^--file=", "", script_arg[1])) else "analysis"
source(file.path(here, "plssem_functions.R"))

run_and_write(URBAN_SPLIT, include_full = FALSE, prefix = "urban",
              script = "analysis/run_metro_grouping.R")
