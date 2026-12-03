"""Markdown tables for the write-up, built from saved study results.

``ratio_table`` compares the DR- and X-learner across base learners and effect
shapes; ``rmse_table`` lists every learner's RMSE in one cell of the grid.
Both return Markdown, which Quarto typesets in the PDF and Jupyter renders in
the walkthrough notebook.
"""

import pandas as pd

from cate_sim.metrics import paired_log_ratio
from cate_sim.plotting import TAU_TITLES

LEARNER_ORDER = ["S", "T", "X", "DR", "DR-oracle"]
RATIO_ROWS = {"rf": "Fixed forest", "rf_cv": "Tuned forest", "spline": "Spline"}


def ratio_table(results: pd.DataFrame, n: int) -> str:
    """Markdown table of the paired DR / X RMSE ratio by base learner and CATE.

    Parameters
    ----------
    results : DataFrame
        Raw accuracy results, possibly from several studies.
    n : int
        Sample size.

    Returns
    -------
    str
        A Markdown table with one row per (base learner, CATE shape) and one
        column per treated share. Bold: the DR-learner is more accurate (the
        interval of two Monte Carlo standard errors lies below 1). Dagger: the
        interval contains 1.
    """
    ratios = paired_log_ratio(results).query("n == @n")
    shares = sorted(ratios["propensity"].unique())
    lines = [
        "| Base learner | CATE | " + " | ".join(f"{e:.0%}" for e in shares) + " |",
        "|:---|:---|" + "---:|" * len(shares),
    ]
    for base, base_label in RATIO_ROWS.items():
        for tau, tau_label in TAU_TITLES.items():
            cell = ratios.query("base == @base and tau == @tau")
            if cell.empty:
                continue
            entries = []
            for row in cell.sort_values("propensity").itertuples():
                text = f"{row.ratio:.2f}"
                if row.high < 1:
                    text = f"**{text}**"
                elif row.low <= 1:
                    text = f"{text}†"
                entries.append(text)
            lines.append(
                f"| {base_label} | {tau_label} | " + " | ".join(entries) + " |"
            )
    return "\n".join(lines) + "\n"


def rmse_table(summary: pd.DataFrame, n: int, tau: str, base: str) -> str:
    """Markdown table of mean RMSE (Monte Carlo SE) by treated share and learner.

    Parameters
    ----------
    summary : DataFrame
        Output of ``metrics.summarise``.
    n : int
        Sample size.
    tau : str
        CATE shape.
    base : str
        Base learner.

    Returns
    -------
    str
        A Markdown table, one row per treated share.
    """
    cell = summary.query("n == @n and tau == @tau and base == @base")
    lines = [
        "| Treated | " + " | ".join(LEARNER_ORDER) + " |",
        "|---|" + "---:|" * len(LEARNER_ORDER),
    ]
    for propensity, rows in cell.groupby("propensity"):
        rows = rows.set_index("learner")
        best = rows.loc[["S", "T", "X", "DR"], "mean_rmse"].idxmin()
        entries = []
        for learner in LEARNER_ORDER:
            mean, se = rows.loc[learner, ["mean_rmse", "mc_se"]]
            text = f"{mean:.3f} ({se:.3f})"
            entries.append(f"**{text}**" if learner == best else text)
        lines.append(f"| {propensity:.0%} | " + " | ".join(entries) + " |")
    return "\n".join(lines) + "\n"
