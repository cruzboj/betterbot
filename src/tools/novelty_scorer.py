"""How many of 3 writers would call an expression novel (0-3), learned from the writers' votes.

Each writer is a yes/no. fit() turns every expression into two weighted rows (yes x its votes, no x raters - votes),
so a logistic regression learns P(one writer says novel); the score is raters x P (0-3, continuous, for ranking).
predict() turns the score into 0-3 with cut points that give the same spread of 0/1/2/3 as the training votes.

X: one row per expression. Its first `n_vector` columns are a model vector (shrunk to `n_components` by PCA); the
other columns are signals, scaled and used as they are. n_vector=0: signals only; n_vector=None: all vector.
"""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class NoveltyScorer(BaseEstimator):
    def __init__(self, n_vector=None, n_components=64, C=0.1, raters=3):
        self.n_vector = n_vector
        self.n_components = n_components
        self.C = C
        self.raters = raters

    def _features(self, width):
        n = width if self.n_vector is None else self.n_vector
        parts = []
        if n:
            parts.append(("vector", make_pipeline(StandardScaler(), PCA(min(self.n_components, n), random_state=0)),
                          list(range(n))))
        if width > n:
            parts.append(("signals", StandardScaler(), list(range(n, width))))
        return ColumnTransformer(parts)

    def fit(self, X, votes):
        X = np.asarray(X, dtype=float); votes = np.asarray(votes, dtype=int)
        self.model_ = make_pipeline(self._features(X.shape[1]), LogisticRegression(C=self.C, max_iter=5000))
        both = np.vstack([X, X])
        said = np.r_[np.ones(len(votes)), np.zeros(len(votes))]
        weight = np.r_[votes, self.raters - votes].astype(float)
        self.model_.fit(both, said, logisticregression__sample_weight=weight)
        # shortcut: cut points from the training scores themselves (a bit optimistic); use held-out scores if 0-3 hits matter more than ranking
        shares = np.cumsum(np.bincount(votes, minlength=self.raters + 1) / len(votes))[:self.raters]
        self.cuts_ = np.quantile(self.predict_score(X), shares)
        return self

    def predict_score(self, X):
        """0-3, continuous: raters x the chance that one writer calls it novel."""
        return self.raters * self.model_.predict_proba(np.asarray(X, dtype=float))[:, 1]

    def predict(self, X):
        """0-3 votes."""
        return np.searchsorted(self.cuts_, self.predict_score(X), side="right")
