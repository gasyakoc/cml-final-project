"""Simulated randomized experiments in which the true CATE is known.

The data-generating process is the one from the Session 5 class demonstration,
which follows the model in Künzel et al. (2019, eq. 1):

    X ~ Uniform[0, 1]^5,   Y(0) = mu0(X) + e0,   Y(1) = mu0(X) + tau(X) + e1,

with independent standard normal noise terms e0 and e1. The control response
surface ``mu0`` is deliberately awkward; the effect ``tau`` is zero, simple, or
as awkward as ``mu0``.

Treatment is assigned by *complete* randomization: exactly
``round(propensity * n)`` units are treated, chosen uniformly at random. The
assignment probability is therefore known exactly, which is the setting in
which the DR-learner's bias term vanishes (Kennedy 2020).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

N_FEATURES = 5

TauFunction = Callable[[np.ndarray], np.ndarray]


def mu0(X: np.ndarray) -> np.ndarray:
    """Expected outcome under control, E[Y(0) | X = x].

    Parameters
    ----------
    X : ndarray of shape (n, N_FEATURES)
        Covariates.

    Returns
    -------
    ndarray of shape (n,)
        The control response surface evaluated at each row of ``X``.
    """
    return (
        2.0 * np.sin(np.pi * X[:, 0])
        + 1.5 * X[:, 1] ** 2
        + 1.0 * X[:, 0] * X[:, 1]
        - 0.5 * X[:, 2]
    )


def tau_zero(X: np.ndarray) -> np.ndarray:
    """No treatment effect for anyone.

    Parameters
    ----------
    X : ndarray of shape (n, N_FEATURES)
        Covariates.

    Returns
    -------
    ndarray of shape (n,)
        Zeros.
    """
    return np.zeros(X.shape[0])


def tau_simple(X: np.ndarray) -> np.ndarray:
    """A CATE that is linear in one covariate and much smoother than ``mu0``.

    Parameters
    ----------
    X : ndarray of shape (n, N_FEATURES)
        Covariates.

    Returns
    -------
    ndarray of shape (n,)
        ``1 + 2 * x1``, ranging from 1 to 3.
    """
    return 1.0 + 2.0 * X[:, 0]


def tau_complex(X: np.ndarray) -> np.ndarray:
    """A CATE as awkward as the control response surface itself.

    Parameters
    ----------
    X : ndarray of shape (n, N_FEATURES)
        Covariates.

    Returns
    -------
    ndarray of shape (n,)
        A non-linear function of four covariates.
    """
    return 1.5 * np.sin(np.pi * X[:, 1]) + 2.0 * X[:, 2] ** 2 + X[:, 0] * X[:, 3]


TAU_FUNCTIONS: dict[str, TauFunction] = {
    "zero": tau_zero,
    "simple": tau_simple,
    "complex": tau_complex,
}


@dataclass(frozen=True)
class Experiment:
    """One simulated randomized experiment.

    Attributes
    ----------
    X : ndarray of shape (n, N_FEATURES)
        Covariates.
    W : ndarray of shape (n,)
        Treatment indicator (1 = treated, 0 = control).
    Y : ndarray of shape (n,)
        Observed outcome, Y = W * Y(1) + (1 - W) * Y(0).
    tau : ndarray of shape (n,)
        True CATE at each row of ``X``. Only exists because this is a
        simulation; estimators never see it.
    propensity : float
        The design's assignment probability, n_treated / n.
    """

    X: np.ndarray
    W: np.ndarray
    Y: np.ndarray
    tau: np.ndarray
    propensity: float


def simulate(
    n: int,
    propensity: float,
    tau_fn: TauFunction,
    rng: np.random.Generator,
    noise_sd: float = 1.0,
) -> Experiment:
    """Draw one completely randomized experiment.

    Parameters
    ----------
    n : int
        Number of units.
    propensity : float
        Target share of treated units; exactly ``round(propensity * n)`` units
        are treated.
    tau_fn : callable
        The true CATE, mapping an (n, N_FEATURES) array to an (n,) array.
    rng : numpy.random.Generator
        Source of randomness. Passing the same generator state reproduces the
        same experiment.
    noise_sd : float, default 1.0
        Standard deviation of the outcome noise in each arm.

    Returns
    -------
    Experiment
        Observable data (X, W, Y) plus the answer key ``tau``.

    Raises
    ------
    ValueError
        If the design would leave either arm empty.
    """
    n_treated = round(propensity * n)
    if not 0 < n_treated < n:
        raise ValueError(
            f"propensity={propensity} with n={n} leaves an arm empty "
            f"({n_treated} treated)."
        )

    X = rng.uniform(0.0, 1.0, size=(n, N_FEATURES))
    W = np.zeros(n, dtype=int)
    W[rng.choice(n, size=n_treated, replace=False)] = 1

    tau = tau_fn(X)
    baseline = mu0(X)
    y0 = baseline + rng.normal(0.0, noise_sd, size=n)
    y1 = baseline + tau + rng.normal(0.0, noise_sd, size=n)

    # Both potential outcomes were generated; only one leaves this function.
    Y = np.where(W == 1, y1, y0)

    return Experiment(X=X, W=W, Y=Y, tau=tau, propensity=n_treated / n)
