"""Accuracy measures and Monte Carlo summaries."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

#: Columns that identify one scenario and base learner.
SCENARIO_COLUMNS = ("n", "propensity", "tau", "base")
#: Columns that identify one cell of an accuracy comparison.
GROUP_COLUMNS = (*SCENARIO_COLUMNS, "learner")


def rmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Root mean squared error of a CATE estimate against the true CATE.

    Evaluated on a large independent test sample, this approximates the root
    of the integrated squared error, sqrt(E[(tau_hat(X) - tau(X))^2]).

    Parameters
    ----------
    estimate : ndarray of shape (m,)
        Estimated CATE at the test points.
    truth : ndarray of shape (m,)
        True CATE at the same points.

    Returns
    -------
    float
        The root mean squared error.
    """
    return float(np.sqrt(np.mean((estimate - truth) ** 2)))


def summarise(results: pd.DataFrame, by: Sequence[str] = GROUP_COLUMNS) -> pd.DataFrame:
    """Average each learner's RMSE over replications, with its Monte Carlo error.

    Parameters
    ----------
    results : DataFrame
        One row per (replication, base learner, learner), with an ``rmse``
        column, as returned by ``experiment.run_study``.
    by : sequence of str, default GROUP_COLUMNS
        Columns identifying one cell of the comparison.

    Returns
    -------
    DataFrame
        One row per cell with ``mean_rmse``, its Monte Carlo standard error
        ``mc_se`` (standard deviation across replications / sqrt(replications)),
        and ``n_reps``.
    """
    grouped = results.groupby(list(by), sort=True)["rmse"]
    summary = grouped.agg(mean_rmse="mean", sd="std", n_reps="count").reset_index()
    summary["mc_se"] = summary["sd"] / np.sqrt(summary["n_reps"])
    return summary.drop(columns="sd")[[*by, "mean_rmse", "mc_se", "n_reps"]]


def paired_log_ratio(
    results: pd.DataFrame, numerator: str = "DR", denominator: str = "X"
) -> pd.DataFrame:
    """Geometric-mean RMSE ratio of two learners, paired within replications.

    Parameters
    ----------
    results : DataFrame
        Raw accuracy results (one row per scenario, rep, base, learner).
    numerator, denominator : str
        Learners to compare.

    Returns
    -------
    DataFrame
        One row per (n, propensity, tau, base) with ``ratio`` =
        exp(mean log(RMSE_num / RMSE_den)), and ``low`` / ``high`` at two
        Monte Carlo standard errors of the mean log ratio.
    """
    keys = list(SCENARIO_COLUMNS)
    wide = results.pivot_table(index=[*keys, "rep"], columns="learner", values="rmse")
    log_ratio = np.log(wide[numerator] / wide[denominator]).groupby(level=keys)
    out = pd.DataFrame(
        {"mean": log_ratio.mean(), "se": log_ratio.std() / np.sqrt(log_ratio.count())}
    ).reset_index()
    out["ratio"] = np.exp(out["mean"])
    out["low"] = np.exp(out["mean"] - 2 * out["se"])
    out["high"] = np.exp(out["mean"] + 2 * out["se"])
    return out
