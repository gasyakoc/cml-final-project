# When does the DR-learner pay off against the X-learner?

Final project for Causal Machine Learning (GRAD-E1487, Hertie School, Fall 2026).
Gasya Koç.

> **Status:** work in progress. The package, tests and simulation studies are in
> place; results, figures and the write-up are not yet.

## Contents

1. [Question](#question)
2. [Repository layout](#repository-layout)
3. [Reproducing the results](#reproducing-the-results)
4. [References](#references)

## Question

In a randomized experiment the propensity score is known, so the DR-learner
(Kennedy 2020) estimates the conditional average treatment effect without bias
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
├── base_learners.py     random forest (fixed or tuned) and additive splines
├── learners.py          S-, T-, X-, DR-learner and the oracle DR benchmark
├── selection.py         choosing a learner without the true CATE
├── metrics.py           RMSE and Monte Carlo summaries
├── experiment.py        one replication; a study over a grid of scenarios
└── studies.py           named studies (grid, base learners, replications)
scripts/
└── run_simulations.py   command-line entry point for the studies
simulation_output/       raw results, one CSV per study
tests/                   unit tests
pyproject.toml, uv.lock  pinned environment
```

## Reproducing the results

Requires [uv](https://docs.astral.sh/uv/). From the repository root:

```
uv sync
uv run pytest
uv run python scripts/run_simulations.py --list
uv run python scripts/run_simulations.py --study crossover
uv run python scripts/run_simulations.py --study spline
uv run python scripts/run_simulations.py --study selection
```

The three studies take roughly 4.5 hours, 5 minutes and 40 minutes on 9 cores.
Every number they produce is a mean over 100 Monte Carlo replications, reported
with its Monte Carlo standard error. `--n-reps 2 --out check.csv` gives a quick
check of any study in a few minutes.

## References

- Chernozhukov, V., Demirer, M., Duflo, E., & Fernández-Val, I. (2025). Fisher–Schultz
  lecture: Generic machine learning inference on heterogeneous treatment effects in
  randomized experiments, with an application to immunization in India.
  *Econometrica* 93(4), 1121–1164.
- Kennedy, E. H. (2020). Towards optimal doubly robust estimation of
  heterogeneous causal effects. arXiv:2004.14497 (version 5, 2023).
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for
  estimating heterogeneous treatment effects using machine learning. *PNAS*
  116(10), 4156–4165.
- Nie, X., & Wager, S. (2021). Quasi-oracle estimation of heterogeneous treatment
  effects. *Biometrika* 108(2), 299–319.
