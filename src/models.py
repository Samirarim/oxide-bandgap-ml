"""Model definitions shared by notebooks 03 and 04."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone


class TwoStepGap(BaseEstimator, RegressorMixin):
    """Step 1: classify metal (gap = 0) vs non-metal.  Step 2: regress the gap of non-metals only.

    predict() returns 0 for compounds classified as metals, otherwise the regressor's prediction.
    Being a scikit-learn estimator, it works with clone(), cross-validation and permutation_importance.
    """

    def __init__(self, classifier, regressor, threshold=0.5):
        self.classifier = classifier
        self.regressor = regressor
        self.threshold = threshold  # P(non-metal) needed to call something a non-metal

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        nonmetal = y > 0
        self.classifier_ = clone(self.classifier).fit(X, nonmetal)
        self.regressor_ = clone(self.regressor).fit(X[nonmetal], y[nonmetal])
        return self

    def predict_proba_nonmetal(self, X):
        proba = self.classifier_.predict_proba(np.asarray(X))
        return proba[:, list(self.classifier_.classes_).index(True)]

    def predict(self, X):
        X = np.asarray(X)
        is_nonmetal = self.predict_proba_nonmetal(X) >= self.threshold
        gap = np.zeros(len(X))
        if is_nonmetal.any():
            gap[is_nonmetal] = np.clip(self.regressor_.predict(X[is_nonmetal]), 0, None)
        return gap
