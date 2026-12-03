import numpy as np
import pandas as pd
import pytest

from cate_sim.metrics import paired_log_ratio, summarise
from cate_sim.tables import ratio_table


def _results(dr_factor: float, n_reps: int = 50) -> pd.DataFrame:
    """Fake accuracy results in which DR's RMSE is X's times ``dr_factor``."""
    rng = np.random.default_rng(0)
    x_rmse = rng.uniform(0.2, 0.4, n_reps)
    keys = {"n": 2000, "propensity": 0.1, "tau": "simple", "base": "rf"}
    rows = [
        {**keys, "learner": learner, "rep": rep, "rmse": value}
        for rep, x in enumerate(x_rmse)
        for learner, value in (("X", x), ("DR", dr_factor * x))
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("factor", [0.5, 1.0, 2.0])
def test_paired_ratio_recovers_a_constant_factor_exactly(factor):
    out = paired_log_ratio(_results(factor))
    assert out["ratio"].item() == pytest.approx(factor)
    assert out["low"].item() == pytest.approx(factor)
    assert out["high"].item() == pytest.approx(factor)


def test_summarise_reports_monte_carlo_error():
    summary = summarise(_results(2.0)).set_index("learner")
    assert summary.loc["DR", "mean_rmse"] == pytest.approx(
        2 * summary.loc["X", "mean_rmse"]
    )
    assert (summary["mc_se"] > 0).all()
    assert (summary["n_reps"] == 50).all()


def test_ratio_table_marks_a_clear_dr_win_in_bold():
    table = ratio_table(_results(0.5), n=2000)
    assert "**0.50**" in table
