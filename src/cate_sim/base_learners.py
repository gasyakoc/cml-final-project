"""Base learners: the regression methods the metalearners are built on.

Every metalearner receives an unfitted scikit-learn regressor as a template and
clones it for each regression it runs, so the *recipe* (S, T, X, DR) is the only
thing that differs between estimators that share a base learner.

Two random-forest variants are provided:

- ``rf``: fixed hyperparameters, identical to the Session 5 demonstration.
- ``rf_cv``: ``min_samples_leaf`` chosen by cross-validation *within each
  regression*, on that regression's own observable target (an outcome, an
  imputed effect, or a pseudo-outcome). The true CATE is never used, so this is
  tuning a practitioner could actually do, and it uses training data only.
"""

from collections.abc import Callable, Sequence

from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

N_TREES = 100
LEAF_GRID = (1, 5, 20, 50)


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
    leaf_grid : sequence of int, default (1, 5, 20, 50)
        Candidate values for ``min_samples_leaf``.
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


BASE_LEARNERS: dict[str, Callable[[], RegressorMixin]] = {
    "rf": random_forest,
    "rf_cv": tuned_random_forest,
}
