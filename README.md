# When does the DR-learner pay off against the X-learner?

Final project for Causal Machine Learning (GRAD-E1487, Hertie School, Fall 2026).
Gasya Koç.

> **Status:** work in progress. The package, tests and simulation runner are in
> place; the main studies, figures and write-up are not yet.

## Contents

1. [Question](#question)
2. [Repository layout](#repository-layout)
3. [Reproducing the results](#reproducing-the-results)
4. [References](#references)

## Question

In a randomized experiment the propensity score is known, so the DR-learner
(Kennedy 2023) estimates the conditional average treatment effect without bias
however poor its outcome models are. The price is variance: its pseudo-outcome
weights each treated unit's residual by 1/e, so the noise grows as the treated
share e shrinks. The X-learner (Künzel et al. 2019) was designed for exactly
that unbalanced regime.

The simulations in the two papers do not overlap: Kennedy's use roughly
balanced arms, while Künzel et al.'s case for the X-learner is about unbalanced
ones. This project maps where the crossover lies as the treated share, sample
size and shape of the effect vary, whether feasible tuning moves it, and
whether a practitioner who cannot see the true effect can tell from the data
which learner to trust.

It extends my Session 5 class demonstration, which compared the S-, T- and
X-learners on the same data-generating process.

## Repository layout

```
src/cate_sim/            the package: all reusable code
├── dgp.py               simulated experiments with a known CATE
├── base_learners.py     random forest, fixed or tuned by cross-validation
├── learners.py          S-, T-, X-, DR-learner and the oracle DR benchmark
├── metrics.py           RMSE and Monte Carlo summaries
├── experiment.py        one replication; a study over a grid of scenarios
└── studies.py           named studies (grid, base learners, replications)
scripts/
└── run_simulations.py   command-line entry point for the studies
simulation_output/       raw results, one CSV per study
tests/                   unit tests for the data-generating process and learners
pyproject.toml, uv.lock  pinned environment
```

## Reproducing the results

Requires [uv](https://docs.astral.sh/uv/). From the repository root:

```
uv sync
uv run pytest
uv run python scripts/run_simulations.py --list
uv run python scripts/run_simulations.py --study pilot
```

## References

- Kennedy, E. H. (2023). Towards optimal doubly robust estimation of
  heterogeneous causal effects. *Electronic Journal of Statistics* 17(2),
  3008–3049.
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for
  estimating heterogeneous treatment effects using machine learning. *PNAS*
  116(10), 4156–4165.
