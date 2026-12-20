"""How many of 3 writers would call an expression novel (0-3), learned from the writers' votes.

Each writer is a yes/no. fit() turns every expression into two weighted rows (yes x its votes, no x raters - votes),
so a logistic regression learns P(one writer says novel); the score is raters x P (0-3, continuous, for ranking).
predict() turns the score into 0-3 with cut points that give the same spread of 0/1/2/3 as the training votes.

X: one row per expression. Its first `n_vector` columns are a model vector (shrunk to `n_components` by PCA); the
other columns are signals, scaled and used as they are. n_vector=0: signals only; n_vector=None: all vector.
n_components=None: the whole vector, no PCA.
"""
import numpy as np
from scipy.sparse import vstack
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def binomial_rows(X, votes, raters=3):
    """Each expression twice: label 1 weighted by its yes votes, label 0 by its no votes. -> rows, labels, weights."""
    votes = np.asarray(votes)
    rows = vstack([X, X]) if hasattr(X, "tocsr") else np.vstack([X, X])
    return rows, np.r_[np.ones(len(votes)), np.zeros(len(votes))], np.r_[votes, raters - votes].astype(float)


def cut_points(score, votes, raters=3):
    """Thresholds on a 0-3 score so the 0/1/2/3 spread matches the given votes."""
    shares = np.cumsum(np.bincount(np.asarray(votes, dtype=int), minlength=raters + 1) / len(votes))[:raters]
    return np.quantile(score, shares)


def words_only_scores(train_expressions, train_votes, test_expressions, C=1.0, raters=3):
    """The baseline that sees only the expression's words: TF-IDF of its words and word pairs, binomial logistic
    regression. -> (0-3 score, 0-3 votes) of the test expressions."""
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    A, B = tfidf.fit_transform(train_expressions), tfidf.transform(test_expressions)
    rows, said, weight = binomial_rows(A, train_votes, raters)
    model = LogisticRegression(C=C, max_iter=5000).fit(rows, said, sample_weight=weight)
    s_train, s_test = raters * model.predict_proba(A)[:, 1], raters * model.predict_proba(B)[:, 1]
    return s_test, np.searchsorted(cut_points(s_train, train_votes, raters), s_test, side="right")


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
            shrink = [] if self.n_components is None else [PCA(min(self.n_components, n), random_state=0)]
            parts.append(("vector", make_pipeline(StandardScaler(), *shrink), list(range(n))))
        if width > n:
            parts.append(("signals", StandardScaler(), list(range(n, width))))
        return ColumnTransformer(parts)

    def fit(self, X, votes):
        X = np.asarray(X, dtype=float); votes = np.asarray(votes, dtype=int)
        self.model_ = make_pipeline(self._features(X.shape[1]), LogisticRegression(C=self.C, max_iter=5000))
        both, said, weight = binomial_rows(X, votes, self.raters)
        self.model_.fit(both, said, logisticregression__sample_weight=weight)
        # shortcut: cut points from the training scores themselves (a bit optimistic); use held-out scores if 0-3 hits matter more than ranking
        self.cuts_ = cut_points(self.predict_score(X), votes, self.raters)
        return self

    def predict_score(self, X):
        """0-3, continuous: raters x the chance that one writer calls it novel."""
        return self.raters * self.model_.predict_proba(np.asarray(X, dtype=float))[:, 1]

    def predict(self, X):
        """0-3 votes."""
        return np.searchsorted(self.cuts_, self.predict_score(X), side="right")
