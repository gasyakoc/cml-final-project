"""Run a named simulation study and save its raw results.

Examples
--------
    uv run python scripts/run_simulations.py --list
    uv run python scripts/run_simulations.py --study pilot --n-jobs 8

Raw results are written to ``simulation_output/<study>.csv`` (one row per
scenario, replication, base learner and learner); a summary table of mean RMSE
with Monte Carlo standard errors is printed.
"""

import argparse
import time
from pathlib import Path

from cate_sim.experiment import run_study
from cate_sim.metrics import summarise
from cate_sim.studies import STUDIES

SEED = 20261211
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "simulation_output"


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns
    -------
    argparse.Namespace
        ``study``, ``n_jobs`` and ``list``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", choices=sorted(STUDIES), help="study to run")
    parser.add_argument(
        "--n-jobs", type=int, default=-1, help="worker processes (-1 = all cores)"
    )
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
    start = time.perf_counter()
    results = run_study(
        study.scenarios, study.bases, study.n_reps, seed=SEED, n_jobs=args.n_jobs
    )
    elapsed = time.perf_counter() - start

    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"{study.name}.csv"
    results.to_csv(path, index=False)

    print(summarise(results).to_string(index=False, float_format="{:.3f}".format))
    print(f"\n{len(results)} rows written to {path} in {elapsed:.0f} s")


if __name__ == "__main__":
    main()
