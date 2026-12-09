# When does the DR-learner pay off against the X-learner?

Final project for Causal Machine Learning (GRAD-E1487, Hertie School, Fall 2026).
Gasya Koç.

- **Paper:** [`writeup/writeup.pdf`](writeup/writeup.pdf) (five pages)
- **Walkthrough:** [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb)
  reproduces every figure and table from the saved results

## Contents

1. [Question](#question)
2. [Main findings](#main-findings)
3. [Repository layout](#repository-layout)
4. [Reproducing the results](#reproducing-the-results)
5. [The three studies](#the-three-studies)
6. [References](#references)

## Question

In a randomized experiment the propensity score is known, so the DR-learner
(Kennedy 2020) estimates the conditional average treatment effect (CATE)
without bias however poor its outcome models are. The price is variance: its
pseudo-outcome weights each treated unit's residual by 1/e, so the noise grows
as the treated share e shrinks. The X-learner (Künzel et al. 2019) was designed
for exactly that unbalanced regime. Kennedy's simulations compare the two
learners only with no effect, an estimated propensity score and half of the
units treated overall, so this project asks:

> In a randomized experiment, when does the DR-learner's guarantee pay off
> against the X-learner, and can a practitioner who never observes the true
> effect tell from the data which one to trust?

It extends my Session 5 class demonstration, which compared the S-, T- and
X-learners in one setting with an untuned random forest.

## Main findings

- **With the demonstration's forest the X-learner wins everywhere.** With
  leaves of five units the DR-learner loses in all 45 scenarios, even when
  given the true outcome models: its second stage cannot average away the
  pseudo-outcome noise.
- **Allowed to smooth heavily, the DR-learner catches up as data grow.** With
  the leaf size tuned by cross-validation from a grid reaching 1,000, the
  DR-learner's second stage picks leaves of 100–500 (the X-learner's
  regressions 5–50). The DR-learner then wins in 12 of 45 scenarios and ties
  in 13, and its relative accuracy improves with both the treated share and
  the sample size: at 2% treated the X-learner wins in 8 of 9 scenarios, while
  at n = 8,000 with at least 5% treated the DR-learner is at least as accurate
  in all 12. With an effect its gains are small (at most 11%) and its losses
  larger (up to 31%).
- **Why.** With the tuned forest, the DR-learner given the true outcome models
  matches or beats the X-learner. What remains at small treated shares is the
  cost of estimating the outcome models, and it shrinks as n grows.
- **Where the guarantee pays off most.** With additive splines, which cannot
  represent an interaction in the outcome surface, the X-learner inherits that
  error and the DR-learner does not: with no effect and at least 10% treated,
  the DR-learner's error is 19–57% lower.
- **Choosing from the data.** The DR and R losses on a validation split detect
  when there is no effect. With an effect and 10% or fewer treated, no
  criterion beats always using the X-learner.

## Repository layout

```
src/cate_sim/              the package: all reusable code
├── dgp.py                 simulated experiments with a known CATE
├── base_learners.py       random forest (fixed or tuned) and additive splines
├── learners.py            S-, T-, X- and DR-learners and their oracle benchmarks
├── selection.py           choosing a learner without the true CATE
├── metrics.py             RMSE, Monte Carlo summaries, paired RMSE ratios
├── experiment.py          one replication; a study over a grid of scenarios
├── studies.py             named studies: grid, base learners, replications, seed
├── plotting.py            the three figures
└── tables.py              the Markdown tables
scripts/
├── run_simulations.py     runs one study, writes simulation_output/<study>.csv
├── check_tuning.py        records the tuned forest's leaf sizes (tuning.csv)
└── make_figures.py        builds figures/ from simulation_output/
simulation_output/         raw results: one row per replication and learner
figures/                   figures (SVG, PNG) and tables (Markdown)
notebooks/
└── walkthrough.ipynb      narrative only: loads results, shows figures and tables
writeup/
├── writeup.qmd            the paper's source (Quarto)
├── writeup.pdf            the paper
└── references.bib
tests/                     unit tests (pytest)
_quarto.yml                Quarto project file, so the paper can embed figures/
pyproject.toml, uv.lock    the environment, with every dependency pinned
```

## Reproducing the results

Requires [uv](https://docs.astral.sh/uv/), which also installs Python if
needed (tested with Python 3.14). Building the PDF additionally requires
[Quarto](https://quarto.org/) 1.4 or later (tested with 1.11.9), which brings
its own Typst typesetter. From the repository root:

```bash
uv sync                                                     # environment from uv.lock
uv run pytest                                               # unit tests
uv run python scripts/run_simulations.py --study crossover  # about 13 hours
uv run python scripts/run_simulations.py --study selection  # about 3 hours
uv run python scripts/run_simulations.py --study spline     # under a minute
uv run python scripts/check_tuning.py                       # about 15 minutes
uv run python scripts/make_figures.py                       # figures/ and tables
uv run jupyter lab notebooks/walkthrough.ipynb              # the walkthrough
quarto render writeup/writeup.qmd                           # writeup/writeup.pdf
```

Run times are for all cores of a 10-core laptop. The saved results in
`simulation_output/` let every step after the simulations run without them.
Each replication's random numbers depend only on the study seed (`SEED` in
`src/cate_sim/studies.py`), the scenario and the replication index, not on the
number of cores or the order of the jobs; the notebook re-runs five
replications and matches them to the saved ones. For a quick check of any
study, `--n-reps 2 --out check.csv` runs two replications per scenario.

## The three studies

| Study | Grid | Base learners | Learners | Replications |
|---|---|---|---|---|
| `crossover` | n ∈ {500, 2000, 8000} × treated share ∈ {2, 5, 10, 25, 50}% × effect ∈ {none, simple, complex} | fixed and tuned random forest | S, T, X, DR, DR oracle | 100 per scenario |
| `spline` | n = 2000, same shares and effects | additive cubic spline with ridge penalty | S, T, X, DR, DR oracle, X oracle | 100 per scenario |
| `selection` | n = 2000, same shares and effects | tuned random forest | S, T, X, DR, chosen by DR loss, R loss or BLP Λ on a 30% validation split | 100 per scenario |

Accuracy is the RMSE of the estimated CATE against the true CATE on an
independent test sample of 5,000 units. The tuned forest chooses the minimum
leaf size from {1, 5, 20, 50, 100, 200, 500, 1000} by three-fold
cross-validation on each regression's own target, using training data only;
`scripts/check_tuning.py` records the chosen sizes. Every
result is reported as a Monte Carlo mean with its standard error.

## References

- Bang, H., & Robins, J. M. (2005). Doubly robust estimation in missing data and
  causal inference models. *Biometrics* 61(4), 962–973.
- Chernozhukov, V., Demirer, M., Duflo, E., & Fernández-Val, I. (2025). Fisher–Schultz
  lecture: Generic machine learning inference on heterogeneous treatment effects in
  randomized experiments, with an application to immunization in India.
  *Econometrica* 93(4), 1121–1164.
- Holland, P. W. (1986). Statistics and causal inference. *Journal of the American
  Statistical Association* 81(396), 945–960.
- Kennedy, E. H. (2020). Towards optimal doubly robust estimation of
  heterogeneous causal effects. arXiv:2004.14497.
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for
  estimating heterogeneous treatment effects using machine learning. *PNAS*
  116(10), 4156–4165.
- Morris, T. P., White, I. R., & Crowther, M. J. (2019). Using simulation studies
  to evaluate statistical methods. *Statistics in Medicine* 38(11), 2074–2102.
- Nie, X., & Wager, S. (2021). Quasi-oracle estimation of heterogeneous treatment
  effects. *Biometrika* 108(2), 299–319.
