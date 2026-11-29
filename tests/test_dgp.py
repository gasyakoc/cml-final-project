import numpy as np
import pytest

from cate_sim.dgp import N_FEATURES, simulate, tau_simple


def test_complete_randomization_treats_exact_share():
    data = simulate(1000, 0.05, tau_simple, np.random.default_rng(1))
    assert data.W.sum() == 50
    assert data.propensity == 0.05
    assert data.X.shape == (1000, N_FEATURES)
    assert data.Y.shape == data.tau.shape == (1000,)


def test_same_seed_same_experiment():
    first = simulate(200, 0.25, tau_simple, np.random.default_rng(7))
    second = simulate(200, 0.25, tau_simple, np.random.default_rng(7))
    np.testing.assert_array_equal(first.Y, second.Y)
    np.testing.assert_array_equal(first.W, second.W)


def test_empty_arm_is_rejected():
    with pytest.raises(ValueError):
        simulate(20, 0.01, tau_simple, np.random.default_rng(0))
