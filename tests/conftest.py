"""
Shared fixtures.

The synthetic data is regenerated once per test session with the same
commands the README gives. Tests marked `r` also run the R analysis; they are
skipped when R or seminr is missing, unless REQUIRE_R=1 (set on CI), in which
case a missing R is an error rather than a silent skip.
"""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "r: needs R with the seminr package")


def run(cmd, env=None, timeout=1800):
    """Run a command from the repo root and fail loudly with its output."""
    full_env = dict(os.environ, **(env or {}))
    done = subprocess.run(cmd, cwd=ROOT, env=full_env, capture_output=True,
                          text=True, timeout=timeout)
    assert done.returncode == 0, (
        f"{' '.join(map(str, cmd))} failed\n--- stdout\n{done.stdout[-3000:]}"
        f"\n--- stderr\n{done.stderr[-3000:]}")
    return done.stdout


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def r_is_available():
    if shutil.which("Rscript") is None:
        return False
    check = subprocess.run(
        ["Rscript", "-e", "for (p in c('seminr','openxlsx','jsonlite')) "
                          "stopifnot(requireNamespace(p, quietly = TRUE))"],
        capture_output=True, text=True)
    return check.returncode == 0


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory):
    """Synthetic raw and cleaned files, made exactly as the README says."""
    folder = tmp_path_factory.mktemp("synthetic_data")
    run([sys.executable, "data_prep/generate_synthetic_data.py", "--out", str(folder)])
    run([sys.executable, "data_prep/clean_survey_data.py", "--folder", str(folder)])
    return folder


@pytest.fixture(scope="session")
def surveys(synthetic_dir):
    """The two cleaned synthetic surveys as data frames."""
    return {name: pd.read_csv(synthetic_dir / f"{name}_clean.csv", encoding="utf-8-sig")
            for name in ("survey_a", "survey_b")}


@pytest.fixture(scope="session")
def need_r():
    if r_is_available():
        return
    if os.environ.get("REQUIRE_R") == "1":
        pytest.fail("REQUIRE_R=1 but Rscript with seminr, openxlsx and jsonlite "
                    "is not available")
    pytest.skip("R with seminr, openxlsx and jsonlite is not installed")


@pytest.fixture(scope="session")
def fresh_r_run(need_r, synthetic_dir, tmp_path_factory):
    """Both R scripts run on the regenerated data with a small bootstrap."""
    out = tmp_path_factory.mktemp("r_results")
    env = {"PLSSEM_NBOOT": "100", "PLSSEM_DATA_DIR": str(synthetic_dir),
           "PLSSEM_OUT_DIR": str(out)}
    run(["Rscript", "analysis/run_plssem.R"], env=env)
    run(["Rscript", "analysis/run_metro_grouping.R"], env=env)
    return out
