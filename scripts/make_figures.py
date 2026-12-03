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
from cate_sim.tables import ratio_table, rmse_table

ROOT = Path(__file__).resolve().parent.parent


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
