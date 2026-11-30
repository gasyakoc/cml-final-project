"""Build every figure and table in the write-up from the saved study results.

Example
-------
    uv run python scripts/make_figures.py

Reads ``simulation_output/{crossover,spline,selection}.csv`` and writes SVG and
PNG figures plus Markdown tables to ``figures/``. ``--input-dir`` and
``--output-dir`` point elsewhere, e.g. at the output of a quick check.
"""

import argparse
from pathlib import Path

import pandas as pd

from cate_sim.metrics import summarise
from cate_sim.plotting import (
    TAU_TITLES,
    apply_style,
    crossover_figure,
    mechanism_figure,
    paired_log_ratio,
    selection_figure,
)
from cate_sim.selection import choose, summarise_selection

ROOT = Path(__file__).resolve().parent.parent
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


def save(fig, path: Path) -> None:
    """Write a figure as SVG (for the write-up) and PNG (for previews).

    Dates are left out of the metadata and SVG element ids are seeded (see
    ``plotting.apply_style``), so unchanged results give byte-identical files.

    Parameters
    ----------
    fig : Figure
        The figure.
    path : Path
        Output path without suffix.
    """
    for suffix in (".svg", ".png"):
        metadata = {"Date": None} if suffix == ".svg" else {"Software": None}
        fig.savefig(path.with_suffix(suffix), metadata=metadata)


def main() -> None:
    """Build all figures and tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=ROOT / "simulation_output")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    crossover = pd.read_csv(args.input_dir / "crossover.csv")
    crossover_summary = summarise(crossover)
    save(crossover_figure(crossover), args.output_dir / "fig1_crossover")
    save(mechanism_figure(crossover_summary), args.output_dir / "fig2_mechanism")

    selection = pd.read_csv(args.input_dir / "selection.csv")
    save(
        selection_figure(summarise_selection(choose(selection))),
        args.output_dir / "fig3_selection",
    )

    spline = pd.read_csv(args.input_dir / "spline.csv")
    spline_summary = summarise(spline)
    (args.output_dir / "table_ratio_n2000.md").write_text(
        ratio_table(pd.concat([crossover, spline]), n=2000)
    )
    tables = {
        "table_rmse_tuned_n2000.md": (crossover_summary, 2000, "simple", "rf_cv"),
        "table_rmse_tuned_n8000.md": (crossover_summary, 8000, "simple", "rf_cv"),
        "table_rmse_spline_n2000.md": (spline_summary, 2000, "simple", "spline"),
    }
    for name, (summary, n, tau, base) in tables.items():
        (args.output_dir / name).write_text(rmse_table(summary, n, tau, base))

    print(f"Figures and tables written to {args.output_dir}")


if __name__ == "__main__":
    main()
