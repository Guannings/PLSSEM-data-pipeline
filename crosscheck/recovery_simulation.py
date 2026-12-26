"""
Does the method give back the answers that were put into the data?

The synthetic-data generator builds the construct scores from fixed
coefficients, so the standardised paths between the constructs are known in
advance (data_prep/generate_synthetic_data.py, population_paths). This script
draws many synthetic surveys, estimates the model on each one exactly as the
pipeline does, and reports for every path

  * the value built into the generator,
  * the average estimate, with and without the consistent-PLS correction,
  * how often the 95% bootstrap interval contains the built-in value, and
  * how often the interval excludes zero (for the two paths that are zero by
    construction, E -> AT and E -> SN, this is the false-alarm rate).

In a small sample the correction does not always have a usable answer: a
resample can give a weakly connected construct weights of mixed sign, and
with them a negative reliability or a corrected correlation beyond 1. Those
resamples are left out of the corrected interval and their share is reported.

It also fits one very large survey, which shows the value the estimator
settles on when sampling noise is gone.

The estimator is crosscheck/pls_numpy.py, which reproduces the R package used
by the analysis scripts to within rounding error (tests/test_r_pipeline.py).

Usage (from the repo root):
    python crosscheck/recovery_simulation.py          # about 3 minutes on 10 cores
    python crosscheck/recovery_simulation.py --reps 20 --boot 50

Output goes to r_results/ (git-ignored) unless --out says otherwise. The
committed table was made with --out results.
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crosscheck.pls_numpy import (  # noqa: E402
    _layout, bootstrap_paths, consistent_paths, estimate, rho_a)
from data_prep.clean_survey_data import clean_frame  # noqa: E402
from data_prep.generate_synthetic_data import (  # noqa: E402
    CONSTRUCTS, STRUCTURAL_MODELS, make_dataset, population_paths)

MODEL_CONSTRUCTS = {
    "baseline": ["AT", "SN", "PBC", "BI"],
    "withE": ["AT", "SN", "PBC", "BI", "E"],
}


def model_layout(model):
    """Item columns, construct names, membership and adjacency for a model."""
    blocks = {c: [f"{c}{i}" for i in range(1, CONSTRUCTS[c] + 1)]
              for c in MODEL_CONSTRUCTS[model]}
    columns = [item for items in blocks.values() for item in items]
    constructs, member, adjacency = _layout(columns, blocks, STRUCTURAL_MODELS[model])
    return columns, constructs, member, adjacency


def fit_both(x, member, adjacency):
    """Path matrices without and with the consistent-PLS correction."""
    coef, _, _, w, corr, _ = estimate(x, member, adjacency)
    return coef, consistent_paths(corr, rho_a(x, member, w), adjacency)


def interval(draws):
    """
    95% percentile interval over the resamples that produced an estimate.

    Returns (interval, share of resamples left out because the estimate was
    not a finite number).
    """
    usable = np.isfinite(draws).all(axis=(1, 2))
    return np.percentile(draws[usable], [2.5, 97.5], axis=0), 1.0 - usable.mean()


def draw_survey(n, seed):
    """One synthetic survey, generated and cleaned as the pipeline does it."""
    rng = np.random.default_rng(seed)
    frame, _, _ = clean_frame(make_dataset(n, rng))
    return frame, rng


def point_estimates(n, seed):
    """Both models' path matrices for one survey, without the bootstrap."""
    frame, _ = draw_survey(n, seed)
    out = {}
    for model in STRUCTURAL_MODELS:
        columns, _, member, adjacency = model_layout(model)
        out[model] = fit_both(frame[columns].to_numpy(dtype=float), member, adjacency)
    return out


def one_survey(task):
    """Generate one survey, estimate both models, bootstrap the intervals."""
    n, seed, n_boot = task
    frame, rng = draw_survey(n, seed)
    out = {}
    for model in STRUCTURAL_MODELS:
        columns, _, member, adjacency = model_layout(model)
        x = frame[columns].to_numpy(dtype=float)
        plain, corrected = fit_both(x, member, adjacency)
        draws, draws_c, not_converged = bootstrap_paths(x, member, adjacency, n_boot, rng)
        plain_ci, _ = interval(draws)
        corrected_ci, left_out = interval(draws_c)
        out[model] = {
            "plain": plain,
            "corrected": corrected,
            "plain_ci": plain_ci,
            "corrected_ci": corrected_ci,
            "left_out": left_out,
            "not_converged": not_converged / n_boot,
        }
    return out


def large_sample_values(n, seed):
    """Estimates from one very large survey: where the estimator settles."""
    rng = np.random.default_rng(seed)
    frame, _, _ = clean_frame(make_dataset(n, rng))
    out = {}
    for model in STRUCTURAL_MODELS:
        columns, _, member, adjacency = model_layout(model)
        out[model] = fit_both(frame[columns].to_numpy(dtype=float), member, adjacency)
    return out


def summarise(model, n, surveys, limits):
    """One row per path: averages, bias, interval coverage."""
    _, constructs, _, adjacency = model_layout(model)
    built_in = population_paths(model)
    rows = []
    for (source, target), truth in built_in.items():
        i, j = constructs.index(source), constructs.index(target)
        assert adjacency[i, j]
        row = {"model": model, "n": n, "source": source, "target": target,
               "built_in": truth,
               "large_sample_pls": limits[model][0][i, j],
               "large_sample_plsc": limits[model][1][i, j]}
        for label, key in (("pls", "plain"), ("plsc", "corrected")):
            est = np.array([s[model][key][i, j] for s in surveys])
            low = np.array([s[model][key + "_ci"][0, i, j] for s in surveys])
            high = np.array([s[model][key + "_ci"][1, i, j] for s in surveys])
            # a survey whose own corrected estimate has no usable answer is
            # left out of the corrected columns and counted below
            ok = np.isfinite(est)
            est, low, high = est[ok], low[ok], high[ok]
            row[f"mean_{label}"] = est.mean()
            row[f"bias_{label}"] = est.mean() - truth
            row[f"sd_{label}"] = est.std(ddof=1)
            row[f"covers_built_in_{label}"] = np.mean((low <= truth) & (truth <= high))
            row[f"excludes_zero_{label}"] = np.mean((low > 0) | (high < 0))
        limit = limits[model][0][i, j]
        low = np.array([s[model]["plain_ci"][0, i, j] for s in surveys])
        high = np.array([s[model]["plain_ci"][1, i, j] for s in surveys])
        row["covers_large_sample_pls"] = np.mean((low <= limit) & (limit <= high))
        # same for every path of a model: share of resamples where the
        # correction could not be computed, and of surveys with at least one
        left_out = np.array([s[model]["left_out"] for s in surveys])
        row["plsc_resamples_left_out"] = left_out.mean()
        row["plsc_surveys_with_any_left_out"] = np.mean(left_out > 0)
        row["plsc_surveys_without_estimate"] = np.mean(
            [not np.isfinite(s[model]["corrected"][i, j]) for s in surveys])
        row["resamples_not_converged"] = np.mean([s[model]["not_converged"] for s in surveys])
        rows.append(row)
    return rows


def run(reps, n_boot, sizes, seed, large_n, workers):
    limits = large_sample_values(large_n, np.random.SeedSequence([seed, 0]))
    rows = []
    with Pool(processes=workers) as pool:
        for n in sizes:
            seeds = np.random.SeedSequence([seed, n]).spawn(reps)
            tasks = [(n, s, n_boot) for s in seeds]
            surveys = pool.map(one_survey, tasks, chunksize=4)
            for model in STRUCTURAL_MODELS:
                rows.extend(summarise(model, n, surveys, limits))
            print(f"n = {n}: {reps} surveys done", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=500, help="surveys per sample size")
    parser.add_argument("--boot", type=int, default=500, help="bootstrap resamples per survey")
    parser.add_argument("--sizes", type=int, nargs="+", default=[150, 300, 600])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--large-n", type=int, default=200_000,
                        help="size of the one very large survey")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", default="r_results",
                        help="output folder (default: r_results, git-ignored)")
    args = parser.parse_args()

    table = run(args.reps, args.boot, args.sizes, args.seed, args.large_n, args.workers)
    os.makedirs(args.out, exist_ok=True)
    table.round(6).to_csv(os.path.join(args.out, "recovery.csv"), index=False,
                          lineterminator="\n")
    settings = {"surveys_per_sample_size": args.reps, "bootstrap_resamples": args.boot,
                "sample_sizes": args.sizes, "seed": args.seed,
                "large_survey_size": args.large_n, "numpy": np.__version__}
    with open(os.path.join(args.out, "recovery.json"), "w") as handle:
        json.dump(settings, handle, indent=2)
        handle.write("\n")
    print(f"wrote {os.path.join(args.out, 'recovery.csv')}")


if __name__ == "__main__":
    main()
