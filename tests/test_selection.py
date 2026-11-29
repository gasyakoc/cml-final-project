import numpy as np
import pandas as pd
import pytest

from cate_sim.dgp import mu0, simulate, tau_simple
from cate_sim.experiment import Scenario, run_study
from cate_sim.learners import dr_pseudo_outcome
from cate_sim.selection import (
    blp_lambda,
    choose,
    dr_loss,
    r_loss,
    run_selection_replication,
    summarise_selection,
)


@pytest.fixture(scope="module")
def validation():
    """A large balanced validation sample with crude outcome models (zero)."""
    data = simulate(100_000, 0.5, tau_simple, np.random.default_rng(11))
    zeros = np.zeros(len(data.Y))
    return data, zeros


def test_losses_prefer_the_truth_even_with_crude_outcome_models(validation):
    data, zeros = validation
    e = data.propensity
    pseudo = dr_pseudo_outcome(data.W, data.Y, zeros, zeros, e)
    truth, shifted = data.tau, data.tau + 0.5

    assert dr_loss(truth, pseudo) < dr_loss(shifted, pseudo)
    assert r_loss(truth, data.W, data.Y, zeros, e) < r_loss(
        shifted, data.W, data.Y, zeros, e
    )


def test_dr_loss_differences_match_mse_differences(validation):
    """With a known e, E[DR loss] = MSE + constant, so differences agree."""
    data, _ = validation
    true_mu0 = mu0(data.X)
    pseudo = dr_pseudo_outcome(
        data.W, data.Y, true_mu0, true_mu0 + data.tau, data.propensity
    )
    shifted = data.tau + 0.5
    gap = dr_loss(shifted, pseudo) - dr_loss(data.tau, pseudo)
    assert gap == pytest.approx(0.25, abs=0.03)


def test_blp_lambda_rewards_ranking_not_scale(validation):
    data, zeros = validation
    e = data.propensity
    noise = np.random.default_rng(12).normal(size=len(data.Y))

    informative = blp_lambda(data.tau, data.W, data.Y, zeros, e)
    rescaled = blp_lambda(10 * data.tau, data.W, data.Y, zeros, e)
    uninformative = blp_lambda(noise, data.W, data.Y, zeros, e)
    constant = blp_lambda(np.ones(len(data.Y)), data.W, data.Y, zeros, e)

    assert informative > 10 * uninformative
    assert rescaled == pytest.approx(informative, rel=1e-6)
    assert constant == 0.0


def test_choose_picks_by_each_criterion_and_computes_regret():
    rows = []
    for learner, rmse_, dr, r, lam in [
        ("S", 0.50, 1.0, 1.0, 0.1),
        ("T", 0.40, 0.9, 1.1, 0.3),
        ("X", 0.30, 1.1, 0.8, 0.2),
        ("DR", 0.35, 0.8, 0.9, 0.4),
    ]:
        rows.append(
            {
                "n": 100,
                "propensity": 0.5,
                "tau": "simple",
                "base": "rf",
                "rep": 0,
                "learner": learner,
                "rmse": rmse_,
                "dr_loss": dr,
                "r_loss": r,
                "blp_lambda": lam,
            }
        )
    choices = choose(pd.DataFrame(rows)).set_index("policy")

    assert choices.loc["dr_loss", "chosen"] == "DR"
    assert choices.loc["r_loss", "chosen"] == "X"
    assert choices.loc["blp_lambda", "chosen"] == "DR"
    assert choices.loc["always X", "regret"] == pytest.approx(0.0)
    assert choices.loc["dr_loss", "regret"] == pytest.approx(0.05)
    assert bool(choices.loc["r_loss", "correct"])


def test_selection_study_runs_end_to_end():
    results = run_study(
        [Scenario(400, 0.25, "simple")],
        bases=("rf",),
        n_reps=2,
        seed=3,
        replication=run_selection_replication,
    )
    assert set(results["learner"]) == {"S", "T", "X", "DR"}
    assert results[["rmse", "dr_loss", "r_loss", "blp_lambda"]].notna().all().all()

    summary = summarise_selection(choose(results))
    assert set(summary["policy"]) == {
        "dr_loss",
        "r_loss",
        "blp_lambda",
        "always X",
        "always DR",
    }
    assert (summary["mean_regret"] >= 0).all()


def test_selection_replication_is_reproducible():
    first = run_selection_replication(Scenario(300, 0.5, "zero"), ("rf",), 0, 9)
    second = run_selection_replication(Scenario(300, 0.5, "zero"), ("rf",), 0, 9)
    assert [r["rmse"] for r in first] == [r["rmse"] for r in second]
