"""Run a named simulation study and save its raw results.

Examples
--------
    uv run python scripts/run_simulations.py --list
    uv run python scripts/run_simulations.py --study crossover
    uv run python scripts/run_simulations.py --study selection --n-reps 2 \
        --out check.csv

Raw results are written to ``simulation_output/<study>.csv`` unless ``--out``
is given; a summary table with Monte Carlo standard errors is printed.
``--n-reps`` overrides the study's replication count, for quick checks only.
"""

import argparse
import time
from functools import partial
from pathlib import Path

import pandas as pd

from cate_sim.experiment import run_replication, run_study
from cate_sim.metrics import summarise
from cate_sim.selection import choose, run_selection_replication, summarise_selection
from cate_sim.studies import STUDIES

SEED = 20261211
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "simulation_output"

REPLICATIONS = {"accuracy": run_replication, "selection": run_selection_replication}


def summary_table(kind: str, results: pd.DataFrame) -> pd.DataFrame:
    """Summarise raw results according to the study's kind.

    Parameters
    ----------
    kind : str
        ``"accuracy"`` or ``"selection"``.
    results : DataFrame
        Raw results of the study.

    Returns
    -------
    DataFrame
        Mean RMSE per learner, or accuracy and regret per selection policy.
    """
    if kind == "selection":
        return summarise_selection(choose(results))
    return summarise(results)


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns
    -------
    argparse.Namespace
        ``study``, ``n_jobs``, ``n_reps``, ``out`` and ``list``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", choices=sorted(STUDIES), help="study to run")
    parser.add_argument(
        "--n-jobs", type=int, default=-1, help="worker processes (-1 = all cores)"
    )
    parser.add_argument(
        "--n-reps", type=int, default=None, help="override replications (checks only)"
    )
    parser.add_argument("--out", type=Path, default=None, help="output CSV path")
    parser.add_argument(
        "--list", action="store_true", help="list the available studies and exit"
    )
    args = parser.parse_args()
    if not args.list and args.study is None:
        parser.error("choose a study with --study, or use --list")
    return args


def main() -> None:
    """Run the requested study, save raw results, print a summary."""
    args = parse_args()
    if args.list:
        for study in STUDIES.values():
            print(f"{study.name:<10} {study.description}")
        return

    study = STUDIES[args.study]
    n_reps = args.n_reps or study.n_reps
    path = args.out or OUTPUT_DIR / f"{study.name}.csv"

    replication = REPLICATIONS[study.kind]
    if study.kind == "accuracy":
        replication = partial(replication, oracles=study.oracles)

    start = time.perf_counter()
    results = run_study(
        study.scenarios,
        study.bases,
        n_reps,
        seed=SEED,
        n_jobs=args.n_jobs,
        replication=replication,
    )
    elapsed = time.perf_counter() - start

    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False)

    table = summary_table(study.kind, results)
    print(table.to_string(index=False, float_format="{:.3f}".format))
    print(f"\n{len(results)} rows written to {path} in {elapsed:.0f} s")


if __name__ == "__main__":
    main()
