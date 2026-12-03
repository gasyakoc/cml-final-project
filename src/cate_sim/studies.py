"""Named simulation studies: which grid, which base learners, how many replications.

- ``crossover``: where, as the treated share, sample size and shape of the
  effect vary, does the DR-learner catch the X-learner? Fixed and tuned
  forests, with the oracle DR benchmark.
- ``spline``: the same comparison at n = 2000 on a smooth, additive base
  learner, to check that the ranking is not an artefact of random forests.
  Adds the X-learner with the true outcome models, which isolates the error
  that misspecified outcome models pass on to the X-learner.
- ``selection``: can criteria computed without the true CATE pick the most
  accurate learner?
"""

from dataclasses import dataclass

from cate_sim.dgp import TAU_FUNCTIONS
from cate_sim.experiment import Scenario

SEED = 20261211  # study-level seed of every saved result in simulation_output/
PROPENSITIES = (0.02, 0.05, 0.10, 0.25, 0.50)
SAMPLE_SIZES = (500, 2000, 8000)
N_REPS = 100


@dataclass(frozen=True)
class Study:
    """A simulation study that ``scripts/run_simulations.py`` can run by name.

    Attributes
    ----------
    name : str
        Identifier; also the stem of the output file.
    description : str
        One sentence on what the study is for.
    scenarios : tuple of Scenario
        Grid cells.
    bases : tuple of str
        Base learners every metalearner is run on.
    n_reps : int
        Monte Carlo replications per scenario.
    kind : str, default "accuracy"
        ``"accuracy"`` scores learners against the true CATE;
        ``"selection"`` also computes the validation criteria.
    oracles : tuple of str, default ("DR",)
        Learners run a second time with the true outcome models (accuracy
        studies only); see ``experiment.build_learners``.
    """

    name: str
    description: str
    scenarios: tuple[Scenario, ...]
    bases: tuple[str, ...]
    n_reps: int
    kind: str = "accuracy"
    oracles: tuple[str, ...] = ("DR",)


def _grid(sample_sizes: tuple[int, ...]) -> tuple[Scenario, ...]:
    """Every combination of sample size, treated share and CATE shape.

    Parameters
    ----------
    sample_sizes : tuple of int
        Training sample sizes to include.

    Returns
    -------
    tuple of Scenario
    """
    return tuple(
        Scenario(n, propensity, tau)
        for n in sample_sizes
        for propensity in PROPENSITIES
        for tau in TAU_FUNCTIONS
    )


CROSSOVER = Study(
    name="crossover",
    description=(
        "Treated share x CATE shape x sample size; S, T, X, DR and oracle DR "
        "on fixed and tuned random forests."
    ),
    scenarios=_grid(SAMPLE_SIZES),
    bases=("rf", "rf_cv"),
    n_reps=N_REPS,
)

SPLINE = Study(
    name="spline",
    description=(
        "Treated share x CATE shape at n = 2000 on additive splines: does the "
        "ranking survive a smooth base learner?"
    ),
    scenarios=_grid((2000,)),
    bases=("spline",),
    n_reps=N_REPS,
    oracles=("DR", "X"),
)

SELECTION = Study(
    name="selection",
    description=(
        "Treated share x CATE shape at n = 2000: do DR loss, R loss and BLP "
        "Lambda on a validation split pick the most accurate learner?"
    ),
    scenarios=_grid((2000,)),
    bases=("rf_cv",),
    n_reps=N_REPS,
    kind="selection",
)

STUDIES: dict[str, Study] = {
    study.name: study for study in (CROSSOVER, SPLINE, SELECTION)
}
