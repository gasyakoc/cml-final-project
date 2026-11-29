"""Named simulation studies: which grid, which base learners, how many replications."""

from dataclasses import dataclass

from cate_sim.dgp import TAU_FUNCTIONS
from cate_sim.experiment import Scenario

PROPENSITIES = (0.02, 0.05, 0.10, 0.25, 0.50)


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
    """

    name: str
    description: str
    scenarios: tuple[Scenario, ...]
    bases: tuple[str, ...]
    n_reps: int


PILOT = Study(
    name="pilot",
    description=(
        "Re-run of the 10 November pilot through the package: treated share x "
        "CATE shape at n = 2000, fixed random forest, 30 replications."
    ),
    scenarios=tuple(
        Scenario(2000, propensity, tau)
        for propensity in PROPENSITIES
        for tau in TAU_FUNCTIONS
    ),
    bases=("rf",),
    n_reps=30,
)

STUDIES: dict[str, Study] = {study.name: study for study in (PILOT,)}
