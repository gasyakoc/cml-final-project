"""Choosing a CATE estimator without seeing the true CATE.

Everywhere else in this package accuracy is RMSE against the true tau, which
no real experiment can compute. This module implements three criteria that
can be computed, each on a held-out validation split of the training data,
and asks whether choosing the estimator they favour recovers the estimator
that is actually most accurate.

- **DR loss**: mean of (phi_hat - tau_hat)^2, where phi_hat is the DR
  pseudo-outcome built with outcome models fitted on the other split. With a
  known propensity E[phi | X] = tau(X) whatever the outcome models, so the
  expected DR loss is the true MSE plus a constant shared by all candidates.
- **R loss** (Nie & Wager 2021, eq. 4): mean of
  ((Y - m_hat) - (W - e) tau_hat)^2 with m(x) = E[Y | X = x]. With a known,
  constant e its expectation is e(1 - e) times the true MSE plus a constant.
- **BLP Lambda** (Chernozhukov et al. 2025, eq. 3.11): |beta_2|^2 Var(S), the
  strength of the best linear predictor of the CATE by the estimate S,
  estimated with their Strategy A (eq. 3.1). In the population
  Lambda = Corr(tau, S)^2 Var(tau) (their eq. 3.11), so it rewards an estimate
  that is linearly correlated with the CATE, whatever its scale, and is
  maximised. With no heterogeneity it is zero for every candidate.

The DR loss is unbiased for differences in MSE between candidates and the R
loss for e(1 - e) times those differences, so both rank candidates without
bias; what separates them in practice is how noisy they are.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from cate_sim.base_learners import BASE_LEARNERS
from cate_sim.dgp import TAU_FUNCTIONS, simulate
from cate_sim.experiment import N_TEST, Scenario, build_learners, replication_rng
from cate_sim.learners import dr_pseudo_outcome
from cate_sim.metrics import SCENARIO_COLUMNS, rmse

VALIDATION_SHARE = 0.3

#: Criterion column -> whether the best candidate minimises or maximises it.
CRITERIA = {"dr_loss": "min", "r_loss": "min", "blp_lambda": "max"}

#: Fixed policies reported alongside the data-driven ones, for comparison.
FIXED_POLICIES = ("X", "DR")


def dr_loss(tau_hat: np.ndarray, pseudo_outcome: np.ndarray) -> float:
    """Mean squared distance between a CATE estimate and DR pseudo-outcomes.

    Parameters
    ----------
    tau_hat : ndarray of shape (m,)
        Candidate's CATE estimate at the validation points.
    pseudo_outcome : ndarray of shape (m,)
        DR pseudo-outcomes at the same points, from outcome models that never
        saw them.

    Returns
    -------
    float
        The DR loss; lower is better.
    """
    return float(np.mean((pseudo_outcome - tau_hat) ** 2))


def r_loss(
    tau_hat: np.ndarray,
    W: np.ndarray,
    Y: np.ndarray,
    m_hat: np.ndarray,
    propensity: float,
) -> float:
    """Robinson-residual loss of Nie & Wager (2021, eq. 4) with a known e.

    Parameters
    ----------
    tau_hat : ndarray of shape (m,)
        Candidate's CATE estimate at the validation points.
    W, Y : ndarray of shape (m,)
        Treatment and outcome at the validation points.
    m_hat : ndarray of shape (m,)
        Estimate of E[Y | X] at the validation points.
    propensity : float
        Assignment probability e.

    Returns
    -------
    float
        The R loss; lower is better.
    """
    residual = (Y - m_hat) - (W - propensity) * tau_hat
    return float(np.mean(residual**2))


def blp_lambda(
    tau_hat: np.ndarray,
    W: np.ndarray,
    Y: np.ndarray,
    baseline: np.ndarray,
    propensity: float,
) -> float:
    """Heterogeneity criterion Lambda of Chernozhukov et al. (2025, eq. 3.11).

    Strategy A (eq. 3.1) regresses Y on [1, B, p, pS, D - p, (D - p)(S - ES)]
    with weights 1 / (p(1 - p)). With a constant, known p the weights are
    constant and p, pS are collinear with 1 and S, so this reduces to OLS of
    Y on [1, B, S, W - e, (W - e)(S - mean S)]. The coefficient on the last
    term is beta_2, and Lambda = beta_2^2 * Var(S).

    Parameters
    ----------
    tau_hat : ndarray of shape (m,)
        Candidate's CATE estimate S at the validation points.
    W, Y : ndarray of shape (m,)
        Treatment and outcome at the validation points.
    baseline : ndarray of shape (m,)
        Noise-reducing proxy B, here an estimate of E[Y(0) | X].
    propensity : float
        Assignment probability e.

    Returns
    -------
    float
        Lambda; higher is better. Zero when the estimate does not vary.
    """
    spread = float(np.var(tau_hat))
    if spread < 1e-12:
        return 0.0
    centred = tau_hat - tau_hat.mean()
    design = np.column_stack(
        [
            np.ones_like(Y),
            baseline,
            tau_hat,
            W - propensity,
            (W - propensity) * centred,
        ]
    )
    coef, *_ = np.linalg.lstsq(design, Y, rcond=None)
    return float(coef[-1] ** 2 * spread)


def run_selection_replication(
    scenario: Scenario,
    bases: Sequence[str],
    rep: int,
    seed: int,
    n_test: int = N_TEST,
    validation_share: float = VALIDATION_SHARE,
) -> list[dict]:
    """Fit every feasible learner on part of one training draw and score it.

    The training draw is the same one ``experiment.run_replication`` uses for
    this (seed, scenario, rep). It is split, stratified on W, into a fitting
    part and a validation part. Learners and the criteria's outcome models are
    fitted on the fitting part only; criteria are computed on the validation
    part; true accuracy is RMSE on the independent test draw.

    Parameters
    ----------
    scenario : Scenario
        The grid cell.
    bases : sequence of str
        Base learners to run the candidates on.
    rep : int
        Replication index.
    seed : int
        Study-level seed.
    n_test : int, default N_TEST
        Size of the test draw.
    validation_share : float, default 0.3
        Share of the training draw held out for the criteria.

    Returns
    -------
    list of dict
        One record per (base learner, candidate) with the scenario parameters,
        ``rep``, the true ``rmse`` and the three criteria.
    """
    rng = replication_rng(seed, scenario, rep)
    tau_fn = TAU_FUNCTIONS[scenario.tau]
    train = simulate(scenario.n, scenario.propensity, tau_fn, rng)
    test = simulate(n_test, scenario.propensity, tau_fn, rng)
    fit, val = train_test_split(
        np.arange(scenario.n),
        test_size=validation_share,
        stratify=train.W,
        random_state=int(rng.integers(2**31)),
    )
    e = train.propensity
    X_fit, W_fit, Y_fit = train.X[fit], train.W[fit], train.Y[fit]
    X_val, W_val, Y_val = train.X[val], train.W[val], train.Y[val]

    records = []
    for base in bases:
        make = BASE_LEARNERS[base]
        mu0_hat = make().fit(X_fit[W_fit == 0], Y_fit[W_fit == 0]).predict(X_val)
        mu1_hat = make().fit(X_fit[W_fit == 1], Y_fit[W_fit == 1]).predict(X_val)
        pseudo = dr_pseudo_outcome(W_val, Y_val, mu0_hat, mu1_hat, e)
        m_hat = (1.0 - e) * mu0_hat + e * mu1_hat

        candidates = build_learners(base, scenario.tau, oracles=())
        for name, learner in candidates.items():
            learner.fit(X_fit, W_fit, Y_fit)
            tau_val = learner.predict(X_val)
            records.append(
                {
                    "n": scenario.n,
                    "propensity": scenario.propensity,
                    "tau": scenario.tau,
                    "base": base,
                    "learner": name,
                    "rep": rep,
                    "rmse": rmse(learner.predict(test.X), test.tau),
                    "dr_loss": dr_loss(tau_val, pseudo),
                    "r_loss": r_loss(tau_val, W_val, Y_val, m_hat, e),
                    "blp_lambda": blp_lambda(tau_val, W_val, Y_val, mu0_hat, e),
                }
            )
    return records


def choose(results: pd.DataFrame) -> pd.DataFrame:
    """Apply every selection policy to every replication.

    Parameters
    ----------
    results : DataFrame
        Output of a selection study: one row per (scenario, rep, candidate).

    Returns
    -------
    DataFrame
        One row per (scenario, rep, policy) with the ``chosen`` learner, the
        ``best`` learner (lowest true RMSE), whether they agree (``correct``),
        and ``regret``: the chosen learner's RMSE minus the best RMSE.
    """
    rows = []
    for keys, group in results.groupby([*SCENARIO_COLUMNS, "rep"], sort=True):
        group = group.set_index("learner")
        best = group["rmse"].idxmin()
        choices = {
            criterion: (
                group[criterion].idxmin()
                if direction == "min"
                else group[criterion].idxmax()
            )
            for criterion, direction in CRITERIA.items()
        }
        choices.update({f"always {name}": name for name in FIXED_POLICIES})
        for policy, chosen in choices.items():
            rows.append(
                {
                    **dict(zip([*SCENARIO_COLUMNS, "rep"], keys, strict=True)),
                    "policy": policy,
                    "chosen": chosen,
                    "best": best,
                    "correct": chosen == best,
                    "regret": group.loc[chosen, "rmse"] - group.loc[best, "rmse"],
                }
            )
    return pd.DataFrame(rows)


def summarise_selection(choices: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and mean regret of each policy, with Monte Carlo errors.

    Parameters
    ----------
    choices : DataFrame
        Output of ``choose``.

    Returns
    -------
    DataFrame
        One row per (scenario, policy) with ``share_correct``,
        ``mean_regret``, its Monte Carlo standard error ``regret_se``, and
        ``n_reps``.
    """
    grouped = choices.groupby([*SCENARIO_COLUMNS, "policy"], sort=True)
    summary = grouped.agg(
        share_correct=("correct", "mean"),
        mean_regret=("regret", "mean"),
        sd=("regret", "std"),
        n_reps=("regret", "count"),
    ).reset_index()
    summary["regret_se"] = summary["sd"] / np.sqrt(summary["n_reps"])
    return summary.drop(columns="sd")
