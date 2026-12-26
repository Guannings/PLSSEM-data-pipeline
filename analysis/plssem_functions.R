# ============================================================
# Shared code for the PLS-SEM scripts
# ============================================================
# Sourced by run_plssem.R and run_metro_grouping.R. It holds the settings,
# the two models, the subgroup splits, and the functions that turn seminr
# objects into plain tables. Sourcing it reads no data and writes no files.
# ============================================================

needed <- c("seminr", "openxlsx", "jsonlite")
missing_pkgs <- needed[!vapply(needed, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  stop("Install these R packages first:  install.packages(c(",
       paste0('"', missing_pkgs, '"', collapse = ", "), "))", call. = FALSE)
}
suppressPackageStartupMessages(library(seminr))

# --- 1. settings -------------------------------------------------
# Each one can be overridden with an environment variable: PLSSEM_DATA_DIR,
# PLSSEM_OUT_DIR, PLSSEM_NBOOT, PLSSEM_SEED, PLSSEM_CORES.
# For example:  PLSSEM_NBOOT=200 Rscript analysis/run_plssem.R
setting <- function(name, default) {
  value <- Sys.getenv(paste0("PLSSEM_", name), unset = "")
  if (!nzchar(value)) return(default)
  if (is.numeric(default)) as.integer(value) else value
}
all_cores <- parallel::detectCores()
if (is.na(all_cores)) all_cores <- 2L

DATA_DIR <- setting("DATA_DIR", "synthetic_data")  # folder with *_clean.csv inputs
OUT_DIR  <- setting("OUT_DIR",  "r_results")       # output folder (git-ignored)
N_BOOT   <- setting("NBOOT",    5000L)             # bootstrap resamples
SEED     <- setting("SEED",     42L)
N_CORES  <- setting("CORES",    max(1L, all_cores - 1L))
SURVEYS  <- c("survey_a", "survey_b")

MIN_GROUP_N   <- 50      # a subgroup smaller than this is skipped
HTMT_LIMIT    <- 0.85    # discriminant validity: upper bound of HTMT must stay below
LOADING_LIMIT <- 0.708   # an item below this shares under half its variance with its construct
EXPECTED_SIGN <- 1       # every path is hypothesised to be positive

# --- 2. the two models --------------------------------------------
# Constructs are Mode A composites, as in the first version of these scripts.
# Their scores still contain item noise, so the stronger paths between them
# come out smaller than the paths between the underlying constructs
# (see results/recovery.csv).
ITEM_COUNTS <- c(AT = 12, SN = 12, PBC = 12, BI = 12, E = 13)

measurement_model <- function(construct_names) {
  do.call(constructs, lapply(construct_names, function(name) {
    composite(name, multi_items(name, 1:ITEM_COUNTS[[name]]), weights = mode_A)
  }))
}

MODELS <- list(
  baseline = list(
    constructs = c("AT", "SN", "PBC", "BI"),
    structure  = relationships(
      paths(from = c("AT", "SN"),        to = "PBC"),
      paths(from = c("AT", "SN", "PBC"), to = "BI"))),
  withE = list(
    constructs = c("AT", "SN", "PBC", "BI", "E"),
    structure  = relationships(
      paths(from = c("AT", "SN"),        to = "PBC"),
      paths(from = c("AT", "SN", "PBC"), to = "BI"),
      paths(from = "E",                  to = c("AT", "SN", "PBC", "BI"))))
)

# --- 3. subgroup splits -------------------------------------------
# A split sorts every respondent into half "a", half "b", or neither (NA).
# A respondent with a missing answer on the split variable lands in neither.
need_columns <- function(df, columns) {
  absent <- setdiff(columns, names(df))
  if (length(absent) > 0) {
    stop("the data has no column named ", paste(absent, collapse = ", "),
         ", which a subgroup split needs", call. = FALSE)
  }
}

by_codes <- function(column, a_codes, b_codes) {
  function(df) {
    need_columns(df, column)
    ifelse(df[[column]] %in% a_codes, "a", ifelse(df[[column]] %in% b_codes, "b", NA))
  }
}

SPLITS <- list(
  city      = list(labels = c(a = "city1",      b = "city2"),     assign = by_codes("City",      1,   2)),
  member12  = list(labels = c(a = "mem12yes",   b = "mem12no"),   assign = by_codes("Member_12", 1,   2)),
  member65  = list(labels = c(a = "mem65yes",   b = "mem65no"),   assign = by_codes("Member_65", 1,   2)),
  gender    = list(labels = c(a = "male",       b = "female"),    assign = by_codes("Gender",    1,   2)),
  education = list(labels = c(a = "edulo",      b = "eduhi"),     assign = by_codes("Education", 1:2, 3:4)),
  age       = list(labels = c(a = "agelo",      b = "agehi"),     assign = by_codes("Age",       1:3, 4:6)),
  income    = list(labels = c(a = "inclo",      b = "inchi"),     assign = by_codes("Income",    1:3, 4:6)),
  residence = list(labels = c(a = "residshort", b = "residlong"), assign = by_codes("Res_Year",  1:2, 3:5))
)

# District codes of the secondary city that count as high-urbanization.
# Placeholders that suit the synthetic data; put your own study's codes here.
METRO_DISTRICTS <- 1:8

# high-urbanization = primary city, plus the listed districts of the secondary
# city; lower-urbanization = the secondary city's other districts. A missing
# city, or a missing district in the secondary city, leaves the respondent out.
URBAN_SPLIT <- list(
  urban = list(
    labels = c(a = "metro", b = "lower"),
    assign = function(df) {
      need_columns(df, c("City", "District"))
      metro <- df$City %in% 1 | (df$City %in% 2 & df$District %in% METRO_DISTRICTS)
      lower <- df$City %in% 2 & !is.na(df$District) & !(df$District %in% METRO_DISTRICTS)
      ifelse(metro, "a", ifelse(lower, "b", NA))
    })
)

# Row numbers of every group. which() drops respondents whose half is NA. The
# first published version indexed four splits (city, gender and the two
# household-member questions) and the city part of the urban split with a raw
# `==` comparison, which turns each missing answer into a blank respondent in
# both halves; its urban split also sent a secondary-city respondent with a
# missing district to the lower group.
build_groups <- function(df, splits, include_full = TRUE) {
  groups <- list()
  if (include_full) {
    groups[["full"]] <- list(label = "full", split = "", rows = seq_len(nrow(df)),
                             unassigned = 0L)
  }
  for (name in names(splits)) {
    half <- splits[[name]]$assign(df)
    for (side in c("a", "b")) {
      label <- splits[[name]]$labels[[side]]
      groups[[label]] <- list(label = label, split = name, rows = which(half == side),
                              unassigned = sum(is.na(half)))
    }
  }
  groups
}

# --- 4. estimation ------------------------------------------------
quietly <- function(expr) {
  result <- NULL
  invisible(utils::capture.output(result <- suppressMessages(expr)))
  result
}

fit_model <- function(data, model_name) {
  spec <- MODELS[[model_name]]
  model <- quietly(estimate_pls(data = data,
                                measurement_model = measurement_model(spec$constructs),
                                structural_model  = spec$structure,
                                missing_value = NA, missing = mean_replacement))
  boot <- quietly(bootstrap_model(seminr_model = model, nboot = N_BOOT,
                                  cores = N_CORES, seed = SEED))
  # seminr hands back the un-bootstrapped model when the bootstrap fails
  if (!inherits(boot, "boot_seminr_model")) {
    stop("the bootstrap failed for model '", model_name, "'", call. = FALSE)
  }
  # ... and silently drops single resamples that fail; say so when it happens
  if (boot$boots < N_BOOT) {
    cat("    note:", N_BOOT - boot$boots, "of", N_BOOT,
        "bootstrap resamples failed and were left out\n")
  }
  # the two summaries are slow to build, so they are made once and reused
  list(model = model, boot = boot, summary = summary(model), boot_summary = summary(boot))
}

# --- 5. tables ----------------------------------------------------
split_path_names <- function(x) {
  parts <- strsplit(x, "->", fixed = TRUE)
  data.frame(From = trimws(vapply(parts, `[`, "", 1)),
             To   = trimws(vapply(parts, `[`, "", 2)), stringsAsFactors = FALSE)
}

stars <- function(p) {
  ifelse(p < 0.001, "***", ifelse(p < 0.01, "**", ifelse(p < 0.05, "*", "ns")))
}

# Structural paths: estimate, bootstrap interval, effect size and collinearity.
# "Supported" needs the hypothesised sign AND a 95% percentile interval that
# lies wholly on that side of zero; the first version used |t| > 1.96, which
# also passed wrong-signed paths. The stars come from the bootstrap t-value
# (normal approximation), so near the 5% line the two can disagree.
# f2 is the value seminr reports, which re-estimates the model without the
# predictor.
table_paths <- function(fit) {
  s  <- fit$summary
  bp <- as.data.frame(fit$boot_summary$bootstrapped_paths)
  out <- cbind(split_path_names(rownames(bp)), data.frame(
    Beta = bp[["Original Est."]], Boot_Mean = bp[["Bootstrap Mean"]],
    Boot_SD = bp[["Bootstrap SD"]], t_value = bp[["T Stat."]],
    CI_low = bp[["2.5% CI"]], CI_high = bp[["97.5% CI"]]))
  out$p_value <- 2 * (1 - pnorm(abs(out$t_value)))
  out$Sig <- stars(out$p_value)
  out$f2  <- mapply(function(from, to) s$fSquare[from, to], out$From, out$To)
  out$VIF <- mapply(function(from, to) {
    v <- s$vif_antecedents[[to]]
    if (length(v) < 2) NA_real_ else as.numeric(v[[from]])
  }, out$From, out$To)
  on_expected_side <- if (EXPECTED_SIGN > 0) out$Beta > 0 & out$CI_low > 0
                      else out$Beta < 0 & out$CI_high < 0
  out$Supported <- ifelse(on_expected_side, "yes", "no")
  out$Resamples_used <- fit$boot$boots
  rownames(out) <- NULL
  out
}

# One row per construct: reliability, R-squared and the measurement checks.
table_quality <- function(fit) {
  s   <- fit$summary
  rel <- unclass(s$reliability)
  loadings <- unclass(s$loadings)
  cross    <- unclass(s$validity$cross_loadings)
  fl       <- unclass(s$validity$fl_criteria)
  fl_full  <- fl
  fl_full[upper.tri(fl_full)] <- t(fl)[upper.tri(fl)]
  fitted   <- unclass(s$paths)
  rows <- lapply(rownames(rel), function(construct) {
    items <- rownames(loadings)[loadings[, construct] != 0]
    own   <- loadings[items, construct]
    other <- apply(abs(cross[items, colnames(cross) != construct, drop = FALSE]), 1, max)
    endogenous <- construct %in% colnames(fitted)
    data.frame(
      Construct = construct,
      Cronbach_alpha = rel[construct, "alpha"], CR_rhoC = rel[construct, "rhoC"],
      rhoA = rel[construct, "rhoA"], AVE = rel[construct, "AVE"],
      R_squared     = if (endogenous) fitted["R^2", construct] else NA_real_,
      Adj_R_squared = if (endogenous) fitted["AdjR^2", construct] else NA_real_,
      Min_loading = min(own),
      Items_below_loading_limit = sum(own < LOADING_LIMIT),
      Max_item_VIF = max(s$validity$vif_items[[construct]]),
      Items_loading_higher_elsewhere = sum(other >= abs(own)),
      FL_sqrt_AVE = fl_full[construct, construct],
      FL_max_correlation = max(abs(fl_full[construct, colnames(fl_full) != construct])),
      stringsAsFactors = FALSE)
  })
  out <- do.call(rbind, rows)
  out$FL_ok <- ifelse(out$FL_sqrt_AVE > out$FL_max_correlation, "yes", "no")
  rownames(out) <- NULL
  out
}

# Discriminant validity: HTMT for every pair of constructs with its bootstrap
# interval. The check is one-sided: the 95th percentile must stay below the limit.
# HTMT averages absolute correlations, which resampling pushes up when the
# true correlations are near zero. For two nearly unrelated constructs the
# interval can therefore sit above the estimate itself; the bound still errs
# on the cautious side.
table_htmt <- function(fit) {
  h     <- unclass(fit$summary$validity$htmt)
  draws <- fit$boot$boot_HTMT
  rows <- list()
  for (i in seq_len(nrow(h))) for (j in seq_len(ncol(h))) {
    if (is.na(h[i, j])) next
    d <- draws[j, i, ]
    if (all(is.na(d))) d <- draws[i, j, ]
    rows[[length(rows) + 1]] <- data.frame(
      Construct_1 = colnames(h)[j], Construct_2 = rownames(h)[i], HTMT = h[i, j],
      CI_low = unname(quantile(d, 0.025)), CI_high = unname(quantile(d, 0.975)),
      Upper_95_one_sided = unname(quantile(d, 0.95)), stringsAsFactors = FALSE)
  }
  out <- do.call(rbind, rows)
  out$Below_limit <- ifelse(out$Upper_95_one_sided < HTMT_LIMIT, "yes", "no")
  out
}

# Indirect and total effects for every pair of constructs joined by a
# mediated route (in these models: through PBC, or through AT and SN).
table_effects <- function(fit) {
  sb <- fit$boot_summary
  pick <- function(tab, effect) {
    # seminr returns a sentence instead of a table when nothing is mediated
    if (is.null(tab) || is.character(tab) || nrow(tab) == 0) return(NULL)
    tab <- as.data.frame(tab)
    cbind(split_path_names(rownames(tab)), data.frame(
      Effect = effect, Estimate = tab[["Original Est."]], Boot_SD = tab[["Bootstrap SD"]],
      CI_low = tab[["2.5% CI"]], CI_high = tab[["97.5% CI"]], stringsAsFactors = FALSE))
  }
  indirect <- pick(sb$bootstrapped_total_indirect_paths, "indirect")
  if (is.null(indirect)) return(NULL)
  key <- function(tab) paste(tab$From, tab$To)
  direct <- pick(sb$bootstrapped_paths, "direct")
  total  <- pick(sb$bootstrapped_total_paths, "total")
  out <- rbind(direct[key(direct) %in% key(indirect), ], indirect,
               total[key(total) %in% key(indirect), ])
  out <- out[order(match(key(out), key(indirect))), ]
  rownames(out) <- NULL
  out
}

# Item level: loading with its bootstrap interval, VIF, and the largest
# loading on any other construct. Written to the workbook only.
table_items <- function(fit) {
  s  <- fit$summary
  bl <- as.data.frame(fit$boot_summary$bootstrapped_loadings)
  names_ <- split_path_names(rownames(bl))
  cross <- unclass(s$validity$cross_loadings)
  vif   <- unlist(unname(lapply(s$validity$vif_items, function(v) v)))
  other <- vapply(seq_len(nrow(names_)), function(r) {
    row <- abs(cross[names_$From[r], colnames(cross) != names_$To[r]])
    names(row)[which.max(row)]
  }, "")
  data.frame(
    Item = names_$From, Construct = names_$To,
    Loading = bl[["Original Est."]], Boot_SD = bl[["Bootstrap SD"]],
    CI_low = bl[["2.5% CI"]], CI_high = bl[["97.5% CI"]],
    VIF = as.numeric(vif[names_$From]),
    Highest_other_construct = other,
    Highest_other_loading = mapply(function(item, construct) cross[item, construct],
                                   names_$From, other),
    stringsAsFactors = FALSE, row.names = NULL)
}

# Is a path different between the two halves of a split? The halves are
# separate respondents, so the estimate of one is independent of the other's
# and the bootstrap draws of one can be subtracted from the draws of the other.
# seminr seeds resample i with seed + i for every fit, which would pair draw i
# of both halves with the same resampling pattern; the second half's draws are
# therefore rotated by half their number before subtracting.
# The standard error is the SD of those differences and the p-value comes from
# z = difference / SE (normal approximation, as for the path stars). A p-value
# counted from the draws would have a floor of 2 / resamples, too coarse for a
# correction over dozens of comparisons.
table_group_difference <- function(a, b) {
  m <- min(dim(a$draws)[3], dim(b$draws)[3])
  shifted <- ((seq_len(m) + m %/% 2 - 1) %% m) + 1
  rows <- lapply(seq_len(nrow(a$paths)), function(r) {
    from <- a$paths$From[r]; to <- a$paths$To[r]
    d <- a$draws[from, to, seq_len(m)] - b$draws[from, to, shifted]
    difference <- a$paths$Beta[r] - b$paths$Beta[r]
    data.frame(
      From = from, To = to, Beta_a = a$paths$Beta[r], Beta_b = b$paths$Beta[r],
      Difference = difference, SE = sd(d),
      CI_low = unname(quantile(d, 0.025)), CI_high = unname(quantile(d, 0.975)),
      z_value = difference / sd(d), p_value = 2 * pnorm(-abs(difference / sd(d))),
      Supported_a = a$paths$Supported[r], Supported_b = b$paths$Supported[r],
      stringsAsFactors = FALSE)
  })
  out <- do.call(rbind, rows)
  out$Verdicts_differ <- ifelse(out$Supported_a != out$Supported_b, "yes", "no")
  out
}

# --- 6. run every group of one survey ------------------------------
with_id <- function(id, tab) {
  if (is.null(tab) || nrow(tab) == 0) return(NULL)
  cbind(id[rep(1, nrow(tab)), , drop = FALSE], tab, row.names = NULL)
}

run_survey <- function(survey, splits, include_full = TRUE) {
  csv <- file.path(DATA_DIR, paste0(survey, "_clean.csv"))
  df  <- read.csv(csv, fileEncoding = "UTF-8-BOM")
  cat("\n###############", toupper(survey), "###############\n")
  cat("loaded", csv, "- N =", nrow(df), "\n")

  tabs <- list(groups = list(), quality = list(), paths = list(), htmt = list(),
               effects = list(), items = list(), group_differences = list())
  kept <- list()   # path table and bootstrap draws of every fit, for the comparisons
  add <- function(name, tab) if (!is.null(tab)) tabs[[name]][[length(tabs[[name]]) + 1]] <<- tab

  for (g in build_groups(df, splits, include_full)) {
    n <- length(g$rows)
    estimated <- n >= MIN_GROUP_N
    add("groups", data.frame(Survey = survey, Group = g$label, Split = g$split, N = n,
                             Unassigned_on_split = g$unassigned,
                             Status = if (estimated) "estimated" else "skipped: too few rows",
                             stringsAsFactors = FALSE))
    if (!estimated) {
      cat("  SKIP", g$label, "(only", n, "rows)\n"); next
    }
    data <- df[g$rows, , drop = FALSE]
    for (model_name in names(MODELS)) {
      cat(sprintf("  %-12s %-9s N = %d\n", g$label, model_name, n))
      fit <- fit_model(data, model_name)
      id  <- data.frame(Survey = survey, Group = g$label, Model = model_name, N = n,
                        stringsAsFactors = FALSE)
      paths <- table_paths(fit)
      add("paths",   with_id(id, paths))
      add("quality", with_id(id, table_quality(fit)))
      add("htmt",    with_id(id, table_htmt(fit)))
      add("effects", with_id(id, table_effects(fit)))
      add("items",   with_id(id, table_items(fit)))
      kept[[g$label]][[model_name]] <- list(paths = paths, draws = fit$boot$boot_paths)
    }
  }

  for (name in names(splits)) {
    labels <- splits[[name]]$labels
    if (!all(labels %in% names(kept))) next
    for (model_name in names(MODELS)) {
      id <- data.frame(Survey = survey, Split = name, Model = model_name,
                       Group_a = labels[["a"]], Group_b = labels[["b"]],
                       stringsAsFactors = FALSE)
      add("group_differences",
          with_id(id, table_group_difference(kept[[labels[["a"]]]][[model_name]],
                                             kept[[labels[["b"]]]][[model_name]])))
    }
  }
  lapply(tabs, function(parts) if (length(parts)) do.call(rbind, parts) else NULL)
}

run_surveys <- function(splits, include_full = TRUE) {
  per_survey <- lapply(SURVEYS, run_survey, splits = splits, include_full = include_full)
  names_ <- names(per_survey[[1]])
  tables <- setNames(lapply(names_, function(name) {
    do.call(rbind, lapply(per_survey, `[[`, name))
  }), names_)
  d <- tables$group_differences
  if (!is.null(d)) {
    # Holm correction over every comparison one script makes for one survey
    # and one model: 8 splits x 5 or 9 paths in run_plssem.R, 1 split in
    # run_metro_grouping.R.
    d$p_holm <- ave(d$p_value, d$Survey, d$Model, FUN = function(p) p.adjust(p, "holm"))
    d <- d[, c(setdiff(names(d), c("Supported_a", "Supported_b", "Verdicts_differ")),
               "Supported_a", "Supported_b", "Verdicts_differ")]
    tables$group_differences <- d
  }
  tables
}

# --- 7. write the outputs -----------------------------------------
# results/ is the one output folder git tracks, and it must only ever hold
# tables made from the synthetic data. Before a run that writes there, the
# inputs are compared with the checksums recorded by the run already in it.
guard_tracked_results <- function(prefix) {
  if (basename(normalizePath(OUT_DIR, mustWork = FALSE)) != "results") return(invisible(TRUE))
  record <- file.path(OUT_DIR, paste0(prefix, "_run_info.json"))
  if (!file.exists(record)) return(invisible(TRUE))
  recorded <- jsonlite::fromJSON(record)$inputs
  for (survey in SURVEYS) {
    csv <- file.path(DATA_DIR, paste0(survey, "_clean.csv"))
    if (!identical(unname(tools::md5sum(csv)), recorded[[survey]]$md5)) {
      stop(csv, " is not the data the tables in ", OUT_DIR, " were made from. ",
           "That folder is tracked by git and reserved for the synthetic run; ",
           "send other results elsewhere with PLSSEM_OUT_DIR.", call. = FALSE)
    }
  }
  invisible(TRUE)
}

round_numbers <- function(tab, digits = 6) {
  numeric_cols <- vapply(tab, is.double, logical(1))
  tab[numeric_cols] <- lapply(tab[numeric_cols], round, digits = digits)
  tab
}

# CSV files hold the summary tables; the workbook adds the item-level sheet.
write_outputs <- function(tables, prefix, script) {
  dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)
  tables <- lapply(tables[!vapply(tables, is.null, logical(1))], round_numbers)
  for (name in setdiff(names(tables), "items")) {
    write.csv(tables[[name]], file.path(OUT_DIR, paste0(prefix, "_", name, ".csv")),
              row.names = FALSE, na = "")
  }
  # without `creator`, the workbook is stamped with the computer's login name
  openxlsx::write.xlsx(tables, file.path(OUT_DIR, paste0(prefix, "_report.xlsx")),
                       overwrite = TRUE, creator = "plssem-data-pipeline")
  inputs <- lapply(SURVEYS, function(survey) {
    csv <- file.path(DATA_DIR, paste0(survey, "_clean.csv"))
    list(file = basename(csv), md5 = unname(tools::md5sum(csv)),
         rows = nrow(read.csv(csv, fileEncoding = "UTF-8-BOM")))
  })
  info <- list(script = script, bootstrap_resamples = N_BOOT, seed = SEED,
               r = R.version.string,
               seminr = as.character(utils::packageVersion("seminr")),
               inputs = setNames(inputs, SURVEYS))
  writeLines(jsonlite::toJSON(info, auto_unbox = TRUE, pretty = TRUE),
             file.path(OUT_DIR, paste0(prefix, "_run_info.json")))
  cat("\nwrote", length(tables) - 1, "CSV tables, a workbook and run details to",
      OUT_DIR, "with the prefix", prefix, "\n")
}

# --- 8. the whole run, as the two scripts call it ------------------
run_and_write <- function(splits, include_full, prefix, script) {
  cat("bootstrap resamples:", N_BOOT, "| seed:", SEED, "| cores:", N_CORES, "\n")
  guard_tracked_results(prefix)
  tables <- run_surveys(splits, include_full = include_full)
  write_outputs(tables, prefix = prefix, script = script)
  cat("\n############### DONE ###############\n")
  invisible(tables)
}
