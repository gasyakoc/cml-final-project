"""Figures for the write-up.

Every figure plots Monte Carlo means with error bars of two Monte Carlo
standard errors, against the treated share on a log scale. Colours follow the
entity, not its rank, and are the same in every figure: the X-learner is blue,
the DR-learner orange (dashed when given the true outcome models). Sample
sizes use one blue ramp, light to dark. Every line also carries a marker, and
lines are labelled directly or by a legend, so no comparison relies on colour
alone.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from cate_sim.studies import PROPENSITIES

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
REFERENCE = "#8a8985"

LEARNER_STYLES = {
    "X": {"label": "X-learner", "color": "#2a78d6", "ls": "-", "marker": "o"},
    "DR": {"label": "DR-learner", "color": "#eb6834", "ls": "-", "marker": "s"},
    "DR-oracle": {
        "label": "DR-learner, true outcome models",
        "color": "#eb6834",
        "ls": (0, (3, 2)),
        "marker": "D",
    },
}
SAMPLE_SIZE_COLOURS = {500: "#6da7ec", 2000: "#2a78d6", 8000: "#184f95"}
BASE_LABELS = {"rf": "Fixed forest", "rf_cv": "Tuned forest"}
POLICY_STYLES = {
    "dr_loss": {"label": "DR loss", "color": "#1baf7a", "ls": "-", "marker": "o"},
    "r_loss": {"label": "R loss", "color": "#e87ba4", "ls": "-", "marker": "s"},
    "blp_lambda": {
        "label": "BLP $\\Lambda$",
        "color": "#6250d6",
        "ls": "-",
        "marker": "^",
    },
    "always X": {"label": "always X", "color": REFERENCE, "ls": "-", "marker": None},
    "always DR": {
        "label": "always DR",
        "color": REFERENCE,
        "ls": (0, (3, 2)),
        "marker": None,
    },
}
TAU_TITLES = {
    "zero": "No effect",
    "simple": "Simple effect",
    "complex": "Complex effect",
}
SHARE_LABELS = ["2%", "5%", "10%", "25%", "50%"]
RATIO_TICKS = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6]
RMSE_TICKS = [0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2]


def apply_style() -> None:
    """Set matplotlib defaults for print: small type, hairline grid, thin lines."""
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "svg.fonttype": "path",
            "svg.hashsalt": "cate-sim",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 1.5,
            "lines.markersize": 4,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
        }
    )


def _share_axis(ax: plt.Axes) -> None:
    """Log-scale x axis labelled with the five treated shares.

    Parameters
    ----------
    ax : Axes
        Axis to format.
    """
    ax.set_xscale("log")
    ax.set_xticks(PROPENSITIES, SHARE_LABELS)
    ax.minorticks_off()
    ax.set_xlim(0.017, 0.58)
    ax.set_xlabel("share of units treated")


def _line(ax: plt.Axes, x, y, se, style: dict) -> None:
    """One series: line with markers and error bars of two standard errors.

    Parameters
    ----------
    ax : Axes
        Target axis.
    x, y, se : array-like
        Positions, means and Monte Carlo standard errors.
    style : dict
        ``label``, ``color``, ``ls`` and ``marker`` for the series.
    """
    ax.errorbar(
        x,
        y,
        yerr=2 * np.asarray(se),
        color=style["color"],
        ls=style["ls"],
        marker=style.get("marker"),
        markeredgecolor="white",
        markeredgewidth=0.8,
        elinewidth=0.8,
        capsize=0,
        label=style["label"],
    )


def _log_y(ax: plt.Axes, ticks: list[float], suffix: str = "") -> None:
    """Log-scale y axis with plain-number tick labels at the given values.

    Parameters
    ----------
    ax : Axes
        Axis to format.
    ticks : list of float
        Tick positions.
    suffix : str, default ""
        Appended to every tick label (e.g. a multiplication sign).
    """
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}{suffix}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())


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
    keys = ["n", "propensity", "tau", "base"]
    wide = results.pivot_table(index=[*keys, "rep"], columns="learner", values="rmse")
    log_ratio = np.log(wide[numerator] / wide[denominator]).groupby(level=keys)
    out = pd.DataFrame(
        {"mean": log_ratio.mean(), "se": log_ratio.std() / np.sqrt(log_ratio.count())}
    ).reset_index()
    out["ratio"] = np.exp(out["mean"])
    out["low"] = np.exp(out["mean"] - 2 * out["se"])
    out["high"] = np.exp(out["mean"] + 2 * out["se"])
    return out


def crossover_figure(results: pd.DataFrame, base: str = "rf_cv") -> Figure:
    """RMSE of the DR-learner relative to the X-learner, by treated share.

    Parameters
    ----------
    results : DataFrame
        Raw results of the ``crossover`` study.
    base : str, default "rf_cv"
        Base learner to show.

    Returns
    -------
    Figure
        One panel per CATE shape; one line per sample size. Below the
        reference line at 1 the DR-learner is more accurate.
    """
    ratios = paired_log_ratio(results).query("base == @base")
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), sharey=True)
    for ax, tau in zip(axes, TAU_TITLES, strict=True):
        ax.axhline(1.0, color=INK_SECONDARY, lw=0.8)
        for n, colour in SAMPLE_SIZE_COLOURS.items():
            cell = ratios.query("tau == @tau and n == @n").sort_values("propensity")
            ax.errorbar(
                cell["propensity"],
                cell["ratio"],
                yerr=[cell["ratio"] - cell["low"], cell["high"] - cell["ratio"]],
                color=colour,
                marker="o",
                markeredgecolor="white",
                markeredgewidth=0.8,
                elinewidth=0.8,
                label=f"n = {n:,}",
            )
        _share_axis(ax)
        ax.set_title(TAU_TITLES[tau], loc="left")
    _log_y(axes[0], RATIO_TICKS, suffix="×")
    axes[0].set_ylabel("RMSE ratio, DR / X")
    axes[0].annotate(
        "DR better below",
        xy=(0.02, 1.0),
        xytext=(0, -9),
        textcoords="offset points",
        fontsize=7,
        color=INK_SECONDARY,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    return fig


def mechanism_figure(
    summary: pd.DataFrame, n: int = 2000, tau: str = "simple"
) -> Figure:
    """X-learner, DR-learner and the oracle DR benchmark, fixed vs tuned forest.

    Parameters
    ----------
    summary : DataFrame
        Output of ``metrics.summarise`` for the ``crossover`` study.
    n : int, default 2000
        Sample size to show.
    tau : str, default "simple"
        CATE shape to show.

    Returns
    -------
    Figure
        Two panels (fixed, tuned forest). The gap between the DR-learner and
        its oracle is the cost of estimating the outcome models; the gap
        between the oracle and the X-learner is what remains when they are
        perfect.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.1), sharey=True)
    for ax, (base, base_label) in zip(axes, BASE_LABELS.items(), strict=True):
        for learner, style in LEARNER_STYLES.items():
            cell = summary.query(
                "n == @n and tau == @tau and base == @base and learner == @learner"
            ).sort_values("propensity")
            _line(
                ax,
                cell["propensity"],
                cell["mean_rmse"],
                cell["mc_se"],
                style,
            )
        _share_axis(ax)
        ax.set_title(base_label, loc="left")
    _log_y(axes[0], RMSE_TICKS)
    axes[0].set_ylabel("RMSE of the CATE estimate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    return fig


def selection_figure(selection_summary: pd.DataFrame) -> Figure:
    """Regret of choosing a learner by each validation criterion.

    Parameters
    ----------
    selection_summary : DataFrame
        Output of ``selection.summarise_selection``.

    Returns
    -------
    Figure
        One panel per CATE shape. Regret is the chosen learner's RMSE minus
        the best learner's RMSE in the same replication; zero is perfect.
    """
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), sharey=True)
    for ax, tau in zip(axes, TAU_TITLES, strict=True):
        for policy, style in POLICY_STYLES.items():
            cell = selection_summary.query(
                "tau == @tau and policy == @policy"
            ).sort_values("propensity")
            _line(
                ax,
                cell["propensity"],
                cell["mean_regret"],
                cell["regret_se"],
                style,
            )
        _share_axis(ax)
        ax.set_title(TAU_TITLES[tau], loc="left")
    axes[0].set_ylabel("regret in RMSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    return fig
