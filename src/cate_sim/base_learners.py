"""Base learners: the regression methods the metalearners are built on.

Every metalearner receives an unfitted scikit-learn regressor as a template and
clones it for each regression it runs, so the *recipe* (S, T, X, DR) is the only
thing that differs between estimators that share a base learner.

Three base learners are provided:

- ``rf``: random forest with fixed hyperparameters, identical to the Session 5
  demonstration.
- ``rf_cv``: random forest whose ``min_samples_leaf`` is chosen by
  cross-validation *within each regression*, on that regression's own
  observable target (an outcome, an imputed effect, or a pseudo-outcome).
- ``spline``: additive cubic splines with a ridge penalty chosen by efficient
  leave-one-out cross-validation; smooth, but unable to represent interactions.

Tuning never uses the true CATE and only ever sees training data, so it is
tuning a practitioner could actually do.
"""

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer

N_TREES = 100
LEAF_GRID = (1, 5, 20, 50, 100, 200, 500, 1000)
SPLINE_KNOTS = 6
RIDGE_ALPHAS = tuple(np.logspace(-3, 3, 13))


def random_forest(
    min_samples_leaf: int = 5, random_state: int = 0
) -> RandomForestRegressor:
    """Random forest with fixed hyperparameters.

    Parameters
    ----------
    min_samples_leaf : int, default 5
        Minimum number of observations in a leaf; larger values give smoother
        fits.
    random_state : int, default 0
        Seed for bootstrap sampling and feature subsampling.

    Returns
    -------
    RandomForestRegressor
        An unfitted forest. ``n_jobs=1`` because parallelism is applied across
        Monte Carlo replications instead.
    """
    return RandomForestRegressor(
        n_estimators=N_TREES,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=1,
    )


def tuned_random_forest(
    leaf_grid: Sequence[int] = LEAF_GRID, cv: int = 3, random_state: int = 0
) -> GridSearchCV:
    """Random forest whose leaf size is chosen by K-fold cross-validation.

    Parameters
    ----------
    leaf_grid : sequence of int, default LEAF_GRID
        Candidate values for ``min_samples_leaf``. The grid reaches 1,000
        because the DR-learner's noisy pseudo-outcome regression needs far
        larger leaves than the X-learner's effect regressions;
        ``scripts/check_tuning.py`` records which values are chosen.
    cv : int, default 3
        Number of cross-validation folds.
    random_state : int, default 0
        Seed passed to the underlying forest.

    Returns
    -------
    GridSearchCV
        An unfitted search object. Calling ``fit`` selects the leaf size with
        the lowest cross-validated mean squared error on the target it is given,
        then refits on all of that data; ``predict`` uses the refitted forest.
    """
    return GridSearchCV(
        random_forest(random_state=random_state),
        param_grid={"min_samples_leaf": list(leaf_grid)},
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=1,
    )


def additive_spline(
    n_knots: int = SPLINE_KNOTS, alphas: Sequence[float] = RIDGE_ALPHAS
) -> Pipeline:
    """Additive cubic-spline regression with a cross-validated ridge penalty.

    Each covariate is expanded into a cubic B-spline basis and the expansions
    are combined linearly, so the fit is a sum of smooth one-dimensional
    functions. The ridge penalty is chosen by efficient leave-one-out
    cross-validation on the regression's own target. Kennedy (2020, Section
    4.4) uses smoothing splines in one dimension; this is a multivariate,
    additive analogue. It cannot represent interactions, so it is misspecified
    for ``dgp.mu0`` (which contains x1 * x2) and for ``dgp.tau_complex``.

    Parameters
    ----------
    n_knots : int, default 6
        Number of knots per covariate.
    alphas : sequence of float, default 13 values from 1e-3 to 1e3
        Candidate ridge penalties.

    Returns
    -------
    Pipeline
        An unfitted spline-expansion-plus-ridge pipeline.
    """
    return make_pipeline(
        SplineTransformer(n_knots=n_knots, degree=3),
        RidgeCV(alphas=list(alphas)),
    )


BASE_LEARNERS: dict[str, Callable[[], RegressorMixin]] = {
    "rf": random_forest,
    "rf_cv": tuned_random_forest,
    "spline": additive_spline,
}
