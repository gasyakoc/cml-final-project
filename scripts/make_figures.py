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
    apply_style,
    crossover_figure,
    mechanism_figure,
    selection_figure,
)
from cate_sim.selection import choose, summarise_selection

ROOT = Path(__file__).resolve().parent.parent
LEARNER_ORDER = ["S", "T", "X", "DR", "DR-oracle"]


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

    Parameters
    ----------
    fig : Figure
        The figure.
    path : Path
        Output path without suffix.
    """
    for suffix in (".svg", ".png"):
        fig.savefig(path.with_suffix(suffix))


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

    spline_summary = summarise(pd.read_csv(args.input_dir / "spline.csv"))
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
