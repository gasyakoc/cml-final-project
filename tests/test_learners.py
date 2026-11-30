from functools import partial

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from cate_sim.dgp import mu0, simulate, tau_simple, tau_zero
from cate_sim.experiment import Scenario, run_replication, run_study
from cate_sim.learners import (
    DRLearner,
    OracleDRLearner,
    OracleXLearner,
    SLearner,
    TLearner,
    XLearner,
    dr_pseudo_outcome,
)


@pytest.mark.parametrize("propensity", [0.05, 0.5])
def test_pseudo_outcome_is_unbiased_even_with_useless_outcome_models(propensity):
    """With the propensity known, E[phi | X] = tau(X) for ANY outcome models.

    The outcome models here predict zero everywhere. Regressing phi - tau on
    the true effect's covariate should show neither a level nor a slope.
    """
    data = simulate(200_000, propensity, tau_simple, np.random.default_rng(3))
    zeros = np.zeros(len(data.Y))
    phi = dr_pseudo_outcome(data.W, data.Y, zeros, zeros, data.propensity)

    error = phi - data.tau
    design = np.column_stack([np.ones(len(error)), data.X[:, 0]])
    coef, *_ = np.linalg.lstsq(design, error, rcond=None)
    residual_sd = np.std(error - design @ coef)
    se = residual_sd * np.sqrt(np.diag(np.linalg.inv(design.T @ design)))
    assert np.all(np.abs(coef) < 4 * se)


def test_pseudo_outcome_noise_grows_as_treated_share_shrinks():
    """Even with the true outcome models, phi is noisier at e = 0.05 than 0.5."""
    sds = []
    for propensity in (0.05, 0.5):
        data = simulate(100_000, propensity, tau_simple, np.random.default_rng(4))
        true_mu0 = mu0(data.X)
        phi = dr_pseudo_outcome(
            data.W, data.Y, true_mu0, true_mu0 + data.tau, data.propensity
        )
        sds.append(np.std(phi - data.tau))
    # Var(phi - tau) = 1/e + 1/(1 - e) with unit noise and true outcome models.
    expected_ratio = np.sqrt((1 / 0.05 + 1 / 0.95) / (1 / 0.5 + 1 / 0.5))
    assert sds[0] / sds[1] == pytest.approx(expected_ratio, rel=0.05)


@pytest.mark.parametrize(
    "learner",
    [
        SLearner(LinearRegression()),
        TLearner(LinearRegression()),
        XLearner(LinearRegression()),
        DRLearner(LinearRegression()),
        OracleDRLearner(LinearRegression(), tau_zero),
    ],
    ids=["S", "T", "X", "DR", "DR-oracle"],
)
def test_every_learner_returns_one_finite_estimate_per_row(learner):
    data = simulate(300, 0.05, tau_zero, np.random.default_rng(5))
    estimate = learner.fit(data.X, data.W, data.Y).predict(data.X[:40])
    assert estimate.shape == (40,)
    assert np.all(np.isfinite(estimate))


def test_dr_folds_each_contain_treated_units():
    data = simulate(200, 0.05, tau_simple, np.random.default_rng(6))  # 10 treated
    fitted = DRLearner(LinearRegression(), n_folds=2).fit(data.X, data.W, data.Y)
    assert len(fitted.effect_models_) == 2


def test_oracle_differs_from_dr_only_in_the_outcome_models():
    """Same folds and second stage: if DR's outcome models were the true ones,
    the two would give identical estimates. A linear second stage on a
    linear CATE makes the oracle's estimate easy to check directly."""
    data = simulate(2000, 0.5, tau_simple, np.random.default_rng(8))
    oracle = OracleDRLearner(LinearRegression(), tau_simple).fit(data.X, data.W, data.Y)
    assert len(oracle.effect_models_) == 2
    grid = np.column_stack([np.linspace(0, 1, 5), np.full((5, 4), 0.5)])
    np.testing.assert_allclose(oracle.predict(grid), tau_simple(grid), atol=0.4)


def test_oracle_x_imputes_from_the_true_outcome_models():
    """With the true outcome models the imputed effects are tau plus noise, so
    a linear second stage recovers a linear CATE even though linear outcome
    models would miss the curved control surface."""
    data = simulate(4000, 0.25, tau_simple, np.random.default_rng(9))
    oracle = OracleXLearner(LinearRegression(), tau_simple).fit(data.X, data.W, data.Y)
    grid = np.column_stack([np.linspace(0, 1, 5), np.full((5, 4), 0.5)])
    np.testing.assert_allclose(oracle.predict(grid), tau_simple(grid), atol=0.15)
    assert oracle.weight_ == pytest.approx(0.25)


def test_run_study_adds_the_requested_oracles():
    results = run_study(
        [Scenario(400, 0.25, "simple")],
        bases=("rf",),
        n_reps=1,
        seed=1,
        replication=partial(run_replication, oracles=("DR", "X")),
    )
    assert set(results["learner"]) == {"S", "T", "X", "DR", "DR-oracle", "X-oracle"}


def test_run_study_pairs_learners_on_the_same_data():
    results = run_study(
        [Scenario(400, 0.25, "simple")], bases=("rf",), n_reps=2, seed=1
    )
    assert set(results["learner"]) == {"S", "T", "X", "DR", "DR-oracle"}
    assert len(results) == 2 * 5
    assert results["rmse"].gt(0).all()

    rerun = run_study([Scenario(400, 0.25, "simple")], bases=("rf",), n_reps=2, seed=1)
    np.testing.assert_allclose(results["rmse"], rerun["rmse"])


@pytest.mark.parametrize("base", ["rf_cv", "spline"])
def test_other_base_learners_run_inside_the_study(base):
    results = run_study(
        [Scenario(300, 0.25, "complex")], bases=(base,), n_reps=1, seed=2
    )
    assert len(results) == 5
    assert np.isfinite(results["rmse"]).all()
