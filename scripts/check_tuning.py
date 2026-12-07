"""Record which leaf sizes the tuned forest chooses, to show the grid does not bind.

Example
-------
    uv run python scripts/check_tuning.py

For every scenario of the ``crossover`` study and its first ``--n-reps``
replications, refits the X-learner, the DR-learner and the DR oracle on the
tuned forest, using the same training draw as the study, and records the leaf
size chosen in each effect regression: the X-learner's two imputed-effect
regressions and the two second-stage regressions of each DR-learner. Writes
``simulation_output/tuning.csv`` and prints how often each leaf size was chosen.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from cate_sim.base_learners import LEAF_GRID, tuned_random_forest
from cate_sim.dgp import TAU_FUNCTIONS, simulate
from cate_sim.experiment import Scenario, replication_rng
from cate_sim.learners import DRLearner, OracleDRLearner, XLearner
from cate_sim.studies import CROSSOVER, SEED

OUTPUT = Path(__file__).resolve().parent.parent / "simulation_output" / "tuning.csv"


def chosen_leaves(scenario: Scenario, rep: int) -> list[dict]:
    """Leaf sizes chosen by tuning in one replication of one scenario.

    Parameters
    ----------
    scenario : Scenario
        The grid cell.
    rep : int
        Replication index; the training draw is the one the study used.

    Returns
    -------
    list of dict
        One record per (learner, regression) with the scenario parameters and
        the chosen ``leaf`` size.
    """
    tau_fn = TAU_FUNCTIONS[scenario.tau]
    train = simulate(
        scenario.n, scenario.propensity, tau_fn, replication_rng(SEED, scenario, rep)
    )
    data = (train.X, train.W, train.Y)
    x = XLearner(tuned_random_forest()).fit(*data)
    regressions = {
        ("X", "treated effects"): x.tau1_,
        ("X", "control effects"): x.tau0_,
    }
    for name, learner in (
        ("DR", DRLearner(tuned_random_forest())),
        ("DR-oracle", OracleDRLearner(tuned_random_forest(), tau_fn)),
    ):
        for fold, search in enumerate(learner.fit(*data).effect_models_, start=1):
            regressions[(name, f"second stage, fold {fold}")] = search
    return [
        {
            **asdict(scenario),
            "rep": rep,
            "learner": learner,
            "regression": regression,
            "leaf": search.best_params_["min_samples_leaf"],
        }
        for (learner, regression), search in regressions.items()
    ]


def main() -> None:
    """Refit the tuned learners, save the chosen leaf sizes, print a summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-reps", type=int, default=3, help="replications per cell")
    parser.add_argument("--n-jobs", type=int, default=-1, help="worker processes")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="output CSV path")
    args = parser.parse_args()

    batches = Parallel(n_jobs=args.n_jobs)(
        delayed(chosen_leaves)(scenario, rep)
        for scenario in CROSSOVER.scenarios
        for rep in range(args.n_reps)
    )
    results = pd.DataFrame([record for batch in batches for record in batch])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)

    counts = pd.crosstab(results["learner"], results["leaf"]).reindex(
        columns=list(LEAF_GRID), fill_value=0
    )
    print("Leaf sizes chosen (count of regressions):")
    print(counts.to_string())
    cap = max(LEAF_GRID)
    at_cap = (results["leaf"] == cap).mean()
    print(f"\nShare of regressions at the largest leaf size, {cap}: {at_cap:.1%}")
    print(f"{len(results)} rows written to {args.out}")


if __name__ == "__main__":
    main()
