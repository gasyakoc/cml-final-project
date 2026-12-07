"""CATE estimators for a completely randomized experiment.

Every estimator shares one interface, so they can be swapped in a loop:

    estimator = SomeLearner(base_learner).fit(X, W, Y)
    tau_hat = estimator.predict(X_new)

``base_learner`` is an unfitted scikit-learn regressor used as a template; it is
cloned for every regression and never fitted itself.

Two families are implemented:

- *Combine outcome models* (Künzel et al. 2019): the S-, T- and X-learners
  model the outcome and then arrange the fitted models into an effect estimate.
  ``OracleXLearner`` is the X-learner given the true outcome models, an
  infeasible benchmark.
- *Regress a pseudo-outcome* (Kennedy 2020): the DR-learner builds, for every
  unit, a noisy but unbiased stand-in for its treatment effect and regresses it
  on X. ``OracleDRLearner`` does the same with the true outcome models and is
  an infeasible benchmark, not an estimator.

The X- and DR-learners use the design's assignment probability
e = n_treated / n, which a completely randomized experiment knows exactly; the
S- and T-learners do not need it. None of them is valid for observational data
without further identification assumptions.
"""

import numpy as np
from sklearn.base import RegressorMixin, clone
from sklearn.model_selection import StratifiedKFold

from cate_sim.dgp import TauFunction, mu0


class SLearner:
    """S-learner: a single regression with the treatment as a feature.

    tau_hat(x) = mu_hat(x, 1) - mu_hat(x, 0), where mu_hat regresses Y on
    (X, W) jointly.

    Parameters
    ----------
    base_learner : sklearn regressor
        Unfitted template, cloned for the one regression.
    """

    def __init__(self, base_learner: RegressorMixin):
        self.base_learner = base_learner

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray) -> "SLearner":
        """Fit the joint outcome model.

        Parameters
        ----------
        X : ndarray of shape (n, p)
            Covariates.
        W : ndarray of shape (n,)
            Treatment indicator.
        Y : ndarray of shape (n,)
            Observed outcome.

        Returns
        -------
        SLearner
            The fitted estimator.
        """
        self.model_ = clone(self.base_learner).fit(np.column_stack([X, W]), Y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Estimate the CATE at each row of ``X``.

        Parameters
        ----------
        X : ndarray of shape (m, p)
            Covariates at which to estimate the effect.

        Returns
        -------
        ndarray of shape (m,)
            Estimated CATE.
        """
        ones, zeros = np.ones(len(X)), np.zeros(len(X))
        return self.model_.predict(np.column_stack([X, ones])) - self.model_.predict(
            np.column_stack([X, zeros])
        )


class TLearner:
    """T-learner: separate outcome models per arm, then subtract.

    tau_hat(x) = mu1_hat(x) - mu0_hat(x).

    Parameters
    ----------
    base_learner : sklearn regressor
        Unfitted template, cloned once per arm.
    """

    def __init__(self, base_learner: RegressorMixin):
        self.base_learner = base_learner

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray) -> "TLearner":
        """Fit one outcome model on each arm.

        Parameters
        ----------
        X : ndarray of shape (n, p)
            Covariates.
        W : ndarray of shape (n,)
            Treatment indicator.
        Y : ndarray of shape (n,)
            Observed outcome.

        Returns
        -------
        TLearner
            The fitted estimator.
        """
        self.model0_ = clone(self.base_learner).fit(X[W == 0], Y[W == 0])
        self.model1_ = clone(self.base_learner).fit(X[W == 1], Y[W == 1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Estimate the CATE at each row of ``X``.

        Parameters
        ----------
        X : ndarray of shape (m, p)
            Covariates at which to estimate the effect.

        Returns
        -------
        ndarray of shape (m,)
            Estimated CATE.
        """
        return self.model1_.predict(X) - self.model0_.predict(X)


class XLearner:
    """X-learner (Künzel et al. 2019): impute effects across arms, then regress.

    Stage 1 fits the T-learner's two outcome models. Stage 2 imputes an effect
    for every unit with the *other* arm's model,

        D1_i = Y_i - mu0_hat(X_i)   (treated),
        D0_i = mu1_hat(X_i) - Y_i   (control),

    and regresses each set of imputed effects on X, giving tau1_hat and
    tau0_hat. Stage 3 combines them as

        tau_hat(x) = g * tau0_hat(x) + (1 - g) * tau1_hat(x),

    with g = e, the assignment probability (Künzel et al., Remark 1, with
    e(x) constant and known). This puts most weight on tau1_hat when treated
    units are scarce, whose imputations lean on the large control arm.

    Parameters
    ----------
    base_learner : sklearn regressor
        Unfitted template, cloned for all four regressions.
    """

    def __init__(self, base_learner: RegressorMixin):
        self.base_learner = base_learner

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray) -> "XLearner":
        """Fit the two outcome models and the two imputed-effect models.

        Parameters
        ----------
        X : ndarray of shape (n, p)
            Covariates.
        W : ndarray of shape (n,)
            Treatment indicator.
        Y : ndarray of shape (n,)
            Observed outcome.

        Returns
        -------
        XLearner
            The fitted estimator.
        """
        treated, control = W == 1, W == 0
        imputed_treated, imputed_control = self._impute(X, W, Y)
        self.tau1_ = clone(self.base_learner).fit(X[treated], imputed_treated)
        self.tau0_ = clone(self.base_learner).fit(X[control], imputed_control)
        self.weight_ = float(treated.mean())
        return self

    def _impute(
        self, X: np.ndarray, W: np.ndarray, Y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Imputed effects from the other arm's fitted outcome model.

        Parameters
        ----------
        X, W, Y : ndarray
            The training sample.

        Returns
        -------
        tuple of ndarray
            D1 for the treated units and D0 for the control units.
        """
        treated, control = W == 1, W == 0
        model0 = clone(self.base_learner).fit(X[control], Y[control])
        model1 = clone(self.base_learner).fit(X[treated], Y[treated])
        return (
            Y[treated] - model0.predict(X[treated]),
            model1.predict(X[control]) - Y[control],
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Estimate the CATE at each row of ``X``.

        Parameters
        ----------
        X : ndarray of shape (m, p)
            Covariates at which to estimate the effect.

        Returns
        -------
        ndarray of shape (m,)
            Estimated CATE.
        """
        return self.weight_ * self.tau0_.predict(X) + (
            1.0 - self.weight_
        ) * self.tau1_.predict(X)


class OracleXLearner(XLearner):
    """Infeasible benchmark: the X-learner given the *true* outcome models.

    Identical to ``XLearner`` - same imputed-effect regressions, same weight -
    except that the imputed effects use the true mu0 and mu1 = mu0 + tau,

        D1_i = Y_i - mu0(X_i)   (treated),
        D0_i = mu1(X_i) - Y_i   (control),

    so they equal the effect plus outcome noise. The gap between ``XLearner``
    and this oracle is the error that the fitted outcome models pass on to the
    X-learner's effect estimate.

    Parameters
    ----------
    base_learner : sklearn regressor
        Unfitted template for the two imputed-effect regressions.
    tau_fn : callable
        The true CATE of the simulation. The control surface is ``dgp.mu0``.
    """

    def __init__(self, base_learner: RegressorMixin, tau_fn: TauFunction):
        super().__init__(base_learner)
        self.tau_fn = tau_fn

    def _impute(
        self, X: np.ndarray, W: np.ndarray, Y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Imputed effects from the true outcome models.

        Parameters
        ----------
        X, W, Y : ndarray
            The training sample.

        Returns
        -------
        tuple of ndarray
            D1 for the treated units and D0 for the control units.
        """
        treated, control = W == 1, W == 0
        Xc = X[control]
        return (
            Y[treated] - mu0(X[treated]),
            mu0(Xc) + self.tau_fn(Xc) - Y[control],
        )


def dr_pseudo_outcome(
    W: np.ndarray,
    Y: np.ndarray,
    mu0_hat: np.ndarray,
    mu1_hat: np.ndarray,
    propensity: float,
) -> np.ndarray:
    """Doubly robust pseudo-outcome (Kennedy 2020, Algorithm 1, step 2).

        phi = (W - e) / (e (1 - e)) * (Y - mu_W(X)) + mu1(X) - mu0(X)

    Its conditional mean given X is the CATE whenever the propensity score e is
    correct, *whatever* the outcome models are. Its variance, however, grows
    like 1 / (e (1 - e)): the residual of a treated unit is multiplied by 1 / e.

    Parameters
    ----------
    W : ndarray of shape (n,)
        Treatment indicator.
    Y : ndarray of shape (n,)
        Observed outcome.
    mu0_hat, mu1_hat : ndarray of shape (n,)
        Outcome-model predictions for each unit under control and treatment.
    propensity : float
        Assignment probability e, strictly between 0 and 1.

    Returns
    -------
    ndarray of shape (n,)
        One pseudo-outcome per unit.
    """
    mu_observed_arm = np.where(W == 1, mu1_hat, mu0_hat)
    weight = (W - propensity) / (propensity * (1.0 - propensity))
    return weight * (Y - mu_observed_arm) + mu1_hat - mu0_hat


class DRLearner:
    """DR-learner (Kennedy 2020, Algorithm 1) with a known propensity score.

    In a randomized experiment the propensity score is known, so step 1 of the
    algorithm fits only the two outcome models. The sample is split into
    ``n_folds`` folds, stratified on W so that every fold contains treated
    units. For each fold k:

    1. fit mu0_hat and mu1_hat on the other folds;
    2. build the pseudo-outcome ``dr_pseudo_outcome`` on fold k;
    3. regress the pseudo-outcome on X within fold k.

    The estimate averages the ``n_folds`` second-stage fits (cross-fitting:
    every unit serves once in each role when ``n_folds=2``). Outcome models
    therefore never see the units whose pseudo-outcomes they produce.

    Parameters
    ----------
    base_learner : sklearn regressor
        Unfitted template, cloned for every outcome and second-stage model.
    n_folds : int, default 2
        Number of sample-splitting folds.
    random_state : int, default 0
        Seed for the fold assignment.
    """

    def __init__(
        self, base_learner: RegressorMixin, n_folds: int = 2, random_state: int = 0
    ):
        self.base_learner = base_learner
        self.n_folds = n_folds
        self.random_state = random_state

    def fit(self, X: np.ndarray, W: np.ndarray, Y: np.ndarray) -> "DRLearner":
        """Fit outcome models and second-stage models with cross-fitting.

        Parameters
        ----------
        X : ndarray of shape (n, p)
            Covariates.
        W : ndarray of shape (n,)
            Treatment indicator.
        Y : ndarray of shape (n,)
            Observed outcome.

        Returns
        -------
        DRLearner
            The fitted estimator.
        """
        propensity = float(W.mean())
        folds = StratifiedKFold(
            n_splits=self.n_folds, shuffle=True, random_state=self.random_state
        )

        self.effect_models_ = []
        for nuisance_idx, effect_idx in folds.split(X, W):
            pseudo = self._pseudo_outcome(X, W, Y, nuisance_idx, effect_idx, propensity)
            model = clone(self.base_learner).fit(X[effect_idx], pseudo)
            self.effect_models_.append(model)
        return self

    def _pseudo_outcome(
        self,
        X: np.ndarray,
        W: np.ndarray,
        Y: np.ndarray,
        nuisance_idx: np.ndarray,
        effect_idx: np.ndarray,
        propensity: float,
    ) -> np.ndarray:
        """Pseudo-outcomes for one fold, from outcome models fitted on the others.

        Parameters
        ----------
        X, W, Y : ndarray
            The full training sample.
        nuisance_idx : ndarray of int
            Rows used to fit the outcome models.
        effect_idx : ndarray of int
            Rows whose pseudo-outcomes are returned.
        propensity : float
            Assignment probability.

        Returns
        -------
        ndarray of shape (len(effect_idx),)
            Pseudo-outcomes for the rows in ``effect_idx``.
        """
        Xn, Wn, Yn = X[nuisance_idx], W[nuisance_idx], Y[nuisance_idx]
        model0 = clone(self.base_learner).fit(Xn[Wn == 0], Yn[Wn == 0])
        model1 = clone(self.base_learner).fit(Xn[Wn == 1], Yn[Wn == 1])

        Xe = X[effect_idx]
        return dr_pseudo_outcome(
            W[effect_idx],
            Y[effect_idx],
            model0.predict(Xe),
            model1.predict(Xe),
            propensity,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Estimate the CATE at each row of ``X``.

        Parameters
        ----------
        X : ndarray of shape (m, p)
            Covariates at which to estimate the effect.

        Returns
        -------
        ndarray of shape (m,)
            Average of the second-stage predictions across folds.
        """
        return np.mean([model.predict(X) for model in self.effect_models_], axis=0)


class OracleDRLearner(DRLearner):
    """Infeasible benchmark: the DR-learner given the *true* outcome models.

    Identical to ``DRLearner`` - same folds, same second-stage regressions,
    same averaging - except that each fold's pseudo-outcome is built from the
    true mu0 and mu1 = mu0 + tau instead of fitted ones. Kennedy (2020,
    Section 4.4) uses the same benchmark. The gap between ``DRLearner`` and
    this oracle is therefore exactly the price of estimating the outcome
    models; the oracle's own error is what remains when they are perfect, i.e.
    the noise carried by the 1 / (e (1 - e)) weight.

    Sharing the fold structure matters. A forest with a fixed leaf size fitted
    once on all n units smooths less than the average of two forests fitted on
    n / 2 units each, so an oracle fitted on all units can lose to the feasible
    DR-learner for reasons that have nothing to do with the outcome models
    (checked on 10 November 2026 before this design was adopted).

    Parameters
    ----------
    base_learner : sklearn regressor
        Unfitted template for the second-stage regressions.
    tau_fn : callable
        The true CATE of the simulation. The control surface is ``dgp.mu0``.
    n_folds : int, default 2
        Number of folds; must match the ``DRLearner`` it is compared with.
    random_state : int, default 0
        Seed for the fold assignment; must match as well.
    """

    def __init__(
        self,
        base_learner: RegressorMixin,
        tau_fn: TauFunction,
        n_folds: int = 2,
        random_state: int = 0,
    ):
        super().__init__(base_learner, n_folds=n_folds, random_state=random_state)
        self.tau_fn = tau_fn

    def _pseudo_outcome(
        self,
        X: np.ndarray,
        W: np.ndarray,
        Y: np.ndarray,
        nuisance_idx: np.ndarray,
        effect_idx: np.ndarray,
        propensity: float,
    ) -> np.ndarray:
        """Pseudo-outcomes for one fold, from the true outcome models.

        Parameters
        ----------
        X, W, Y : ndarray
            The full training sample.
        nuisance_idx : ndarray of int
            Unused: nothing is estimated.
        effect_idx : ndarray of int
            Rows whose pseudo-outcomes are returned.
        propensity : float
            Assignment probability.

        Returns
        -------
        ndarray of shape (len(effect_idx),)
            Pseudo-outcomes for the rows in ``effect_idx``.
        """
        Xe = X[effect_idx]
        true_mu0 = mu0(Xe)
        true_mu1 = true_mu0 + self.tau_fn(Xe)
        return dr_pseudo_outcome(
            W[effect_idx], Y[effect_idx], true_mu0, true_mu1, propensity
        )
