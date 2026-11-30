"""Monte Carlo machinery: one replication, and a study over a grid of scenarios.

Design choices that matter for the comparisons:

- *Common random numbers.* Within a replication, every learner and every base
  learner is fitted to the same training draw and scored on the same test draw,
  so differences between learners are not differences between datasets.
- *Reproducible, order-free seeding.* Each replication's random stream is
  derived from the study seed plus the scenario's parameters and the
  replication index, not from its position in a job list. Adding scenarios to
  a grid therefore leaves existing results unchanged.
- *Out-of-sample scoring.* Accuracy is measured against the true CATE on an
  independent test draw that no model was fitted or tuned on.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cate_sim.base_learners import BASE_LEARNERS
from cate_sim.dgp import TAU_FUNCTIONS, simulate
from cate_sim.learners import (
    DRLearner,
    OracleDRLearner,
    OracleXLearner,
    SLearner,
    TLearner,
    XLearner,
)
from cate_sim.metrics import rmse

N_TEST = 5000


@dataclass(frozen=True)
class Scenario:
    """One cell of the simulation grid.

    Attributes
    ----------
    n : int
        Training sample size.
    propensity : float
        Share of units treated.
    tau : str
        Name of the true CATE, a key of ``dgp.TAU_FUNCTIONS``.
    """

    n: int
    propensity: float
    tau: str

    def seed_key(self) -> tuple[int, int, int]:
        """Integers that identify this scenario when deriving random streams.

        Returns
        -------
        tuple of int
            (n, propensity in basis points, index of ``tau``).
        """
        return (
            self.n,
            round(self.propensity * 10_000),
            list(TAU_FUNCTIONS).index(self.tau),
        )


ORACLES = {"DR": OracleDRLearner, "X": OracleXLearner}


def build_learners(
    base: str, tau: str, oracles: Sequence[str] = ("DR",)
) -> dict[str, object]:
    """Create one unfitted instance of every estimator on a given base learner.

    Parameters
    ----------
    base : str
        Name of the base learner, a key of ``base_learners.BASE_LEARNERS``.
    tau : str
        Name of the true CATE; only the oracle benchmarks use it.
    oracles : sequence of str, default ("DR",)
        Learners whose infeasible version with the true outcome models is
        added, as ``"<name>-oracle"``; keys of ``ORACLES``. Empty wherever only
        feasible estimators make sense, e.g. model selection.

    Returns
    -------
    dict
        Learner name -> unfitted estimator.
    """
    make = BASE_LEARNERS[base]
    learners = {
        "S": SLearner(make()),
        "T": TLearner(make()),
        "X": XLearner(make()),
        "DR": DRLearner(make()),
    }
    for name in oracles:
        learners[f"{name}-oracle"] = ORACLES[name](make(), TAU_FUNCTIONS[tau])
    return learners


def replication_rng(seed: int, scenario: Scenario, rep: int) -> np.random.Generator:
    """Random generator for one replication of one scenario.

    Parameters
    ----------
    seed : int
        Study-level seed.
    scenario : Scenario
        The grid cell.
    rep : int
        Replication index.

    Returns
    -------
    numpy.random.Generator
        A generator whose stream depends only on (seed, scenario, rep).
    """
    sequence = np.random.SeedSequence(seed, spawn_key=(*scenario.seed_key(), rep))
    return np.random.default_rng(sequence)


def run_replication(
    scenario: Scenario,
    bases: Sequence[str],
    rep: int,
    seed: int,
    n_test: int = N_TEST,
    oracles: Sequence[str] = ("DR",),
) -> list[dict]:
    """Draw one training and one test experiment, fit and score every learner.

    Parameters
    ----------
    scenario : Scenario
        The grid cell.
    bases : sequence of str
        Base learners to run every metalearner on.
    rep : int
        Replication index.
    seed : int
        Study-level seed.
    n_test : int, default N_TEST
        Size of the independent test draw used for scoring.
    oracles : sequence of str, default ("DR",)
        Oracle benchmarks to add; see ``build_learners``.

    Returns
    -------
    list of dict
        One record per (base learner, learner) with the scenario parameters,
        ``rmse``, ``bias`` (mean of estimate minus truth) and ``seconds``
        (fit plus predict time).
    """
    rng = replication_rng(seed, scenario, rep)
    tau_fn = TAU_FUNCTIONS[scenario.tau]
    train = simulate(scenario.n, scenario.propensity, tau_fn, rng)
    test = simulate(n_test, scenario.propensity, tau_fn, rng)

    records = []
    for base in bases:
        for name, learner in build_learners(base, scenario.tau, oracles).items():
            start = time.perf_counter()
            estimate = learner.fit(train.X, train.W, train.Y).predict(test.X)
            records.append(
                {
                    **asdict(scenario),
                    "base": base,
                    "learner": name,
                    "rep": rep,
                    "rmse": rmse(estimate, test.tau),
                    "bias": float(np.mean(estimate - test.tau)),
                    "seconds": time.perf_counter() - start,
                }
            )
    return records


def run_study(
    scenarios: Sequence[Scenario],
    bases: Sequence[str],
    n_reps: int,
    seed: int,
    n_jobs: int = 1,
    n_test: int = N_TEST,
    replication: Callable[..., list[dict]] = run_replication,
) -> pd.DataFrame:
    """Run ``n_reps`` replications of every scenario, in parallel.

    Parameters
    ----------
    scenarios : sequence of Scenario
        Grid cells to simulate.
    bases : sequence of str
        Base learners to run every metalearner on.
    n_reps : int
        Monte Carlo replications per scenario.
    seed : int
        Study-level seed.
    n_jobs : int, default 1
        Number of worker processes (``-1`` uses all cores).
    n_test : int, default N_TEST
        Size of each test draw.
    replication : callable, default run_replication
        Function run once per (scenario, rep), with the same signature as
        ``run_replication``; ``selection.run_selection_replication`` is the
        other one.

    Returns
    -------
    DataFrame
        Raw results, one row per record returned by ``replication``.
    """
    jobs = [(scenario, rep) for scenario in scenarios for rep in range(n_reps)]
    batches = Parallel(n_jobs=n_jobs)(
        delayed(replication)(scenario, tuple(bases), rep, seed, n_test)
        for scenario, rep in jobs
    )
    return pd.DataFrame([record for batch in batches for record in batch])
