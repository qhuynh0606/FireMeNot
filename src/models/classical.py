"""The proposal's machine-learning models, all built on the same image features.

Owner: Machine-Learning / Model Lead (prototype implementation)

  * Logistic regression: simple baseline, gives a probability of smoke
  * K-nearest neighbors: classifies by similarity to labeled images
  * SVM (RBF kernel): non-linear decision boundary
  * Random forest and gradient boosting: ensembles of decision trees
  * Soft-vote ensemble: averages the probabilities of LR, SVM, RF and GB

Every model uses class_weight="balanced" where available, so missing smoke counts
as much as a false alarm even if one class has more images.
"""

from __future__ import annotations

import numpy as np

from .base import SmokeClassifier
from .features import extract_features

SEED = 450


class FeatureModel(SmokeClassifier):
    """Base for models that run on src.models.features.extract_features output."""

    def make_estimator(self, n_samples: int):
        raise NotImplementedError

    def fit(self, X, y):
        return self.fit_features(extract_features(X), y)

    def predict_proba(self, X):
        return self.predict_proba_features(extract_features(X))

    def fit_features(self, F, y):
        F = np.asarray(F, dtype=np.float32)
        y = np.asarray(y).astype(int)
        self.single_class_ = None
        if len(np.unique(y)) < 2:
            # Can't learn a boundary from one class; predict that class.
            self.single_class_ = int(y[0])
            return self
        self.estimator_ = self.make_estimator(len(F)).fit(F, y)
        return self

    def predict_proba_features(self, F):
        F = np.asarray(F, dtype=np.float32)
        if getattr(self, "single_class_", None) is not None:
            return np.full(len(F), float(self.single_class_))
        proba = self.estimator_.predict_proba(F)
        return proba[:, list(self.estimator_.classes_).index(1)].astype(float)


def _scaled(clf):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), clf)


class LogisticRegressionModel(FeatureModel):
    name = "logistic-regression"

    def __init__(self, C: float = 0.1):
        self.C = C

    def make_estimator(self, n_samples):
        from sklearn.linear_model import LogisticRegression

        return _scaled(LogisticRegression(C=self.C, class_weight="balanced", max_iter=3000))


class KNNModel(FeatureModel):
    name = "knn"

    def __init__(self, k: int = 15):
        self.k = k

    def make_estimator(self, n_samples):
        from sklearn.decomposition import PCA
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # PCA first: distances in ~360 raw dimensions are dominated by noise.
        n_comp = max(1, min(40, n_samples - 1))
        k = max(1, min(self.k, n_samples // 4))
        return make_pipeline(StandardScaler(), PCA(n_components=n_comp, random_state=SEED),
                             KNeighborsClassifier(n_neighbors=k, weights="distance"))


class SVMModel(FeatureModel):
    name = "svm"

    def __init__(self, C: float = 1.0):
        self.C = C

    def make_estimator(self, n_samples):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.svm import SVC

        # SVMs give a score, not a probability; calibration turns the score into P(smoke).
        svc = SVC(kernel="rbf", C=self.C, gamma="scale", class_weight="balanced", random_state=SEED)
        return _scaled(CalibratedClassifierCV(svc, ensemble=False, cv=self.cv_folds_))

    def fit_features(self, F, y):
        counts = np.bincount(np.asarray(y).astype(int), minlength=2)
        self.cv_folds_ = int(max(2, min(5, counts.min())))
        return super().fit_features(F, y)


class RandomForestModel(FeatureModel):
    name = "random-forest"

    def __init__(self, n_trees: int = 300):
        self.n_trees = n_trees

    def make_estimator(self, n_samples):
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators=self.n_trees, min_samples_leaf=2,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)


class GradientBoostingModel(FeatureModel):
    name = "gradient-boosting"

    def make_estimator(self, n_samples):
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                              min_samples_leaf=max(2, min(20, n_samples // 10)),
                                              class_weight="balanced", random_state=SEED)


class EnsembleModel(FeatureModel):
    """Soft vote: the average P(smoke) of logistic regression, SVM, random forest and boosting."""

    name = "ensemble-vote"
    MEMBERS = (LogisticRegressionModel, SVMModel, RandomForestModel, GradientBoostingModel)

    def fit_features(self, F, y):
        self.members_ = [m().fit_features(F, y) for m in self.MEMBERS]
        return self

    def predict_proba_features(self, F):
        return np.mean([m.predict_proba_features(F) for m in self.members_], axis=0)
