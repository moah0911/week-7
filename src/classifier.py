import logging
from typing import List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class CoherenceClassifier:
    """
    Logistic Regression classifier for paragraph coherence.

    Features: [coherence_score, neighbor_score, n_shifts, entropy_coherence_score]
    Labels:   1 = coherent, 0 = incoherent

    Usage:
        clf = CoherenceClassifier()
        clf.train(X, y)
        predictions = clf.predict(X_new)
        probabilities = clf.predict_proba(X_new)
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            class_weight="balanced",
        )
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
    ) -> dict:
        """
        Train the classifier with train/test split.

        Parameters
        ----------
        X : np.ndarray of shape (N, 4)
            Feature matrix: [coherence_score, neighbor_score, n_shifts, entropy_coherence_score]
        y : np.ndarray of shape (N,)
            Binary labels: 1=coherent, 0=incoherent
        test_size : float
            Fraction of data to hold out for testing

        Returns
        -------
        dict with train/test metrics
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True

        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)

        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

        n_features = X_train.shape[1]
        feature_names = ["coherence_score", "neighbor_score", "n_shifts", "entropy_coherence_score"][:n_features]
        feature_importance = {
            name: float(self.model.coef_[0][i]) for i, name in enumerate(feature_names)
        }

        metrics = {
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "test_accuracy": float(accuracy_score(y_test, test_pred)),
            "train_f1": float(f1_score(y_train, train_pred, zero_division=0)),
            "test_f1": float(f1_score(y_test, test_pred, zero_division=0)),
            "train_precision": float(precision_score(y_train, train_pred, zero_division=0)),
            "test_precision": float(precision_score(y_test, test_pred, zero_division=0)),
            "train_recall": float(recall_score(y_train, train_pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, test_pred, zero_division=0)),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": n_features,
            "feature_importance": feature_importance,
        }

        logger.info(
            f"Classifier trained. "
            f"Train acc: {metrics['train_accuracy']:.4f}, "
            f"Test acc: {metrics['test_accuracy']:.4f}, "
            f"Test F1: {metrics['test_f1']:.4f}"
        )

        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary labels for new data."""
        if not self.is_trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return self.model.predict(X_scaled)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities for new data."""
        if not self.is_trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return self.model.predict_proba(X_scaled)

    def get_decision_boundary(self) -> dict:
        """Return model coefficients and intercept."""
        if not self.is_trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        return {
            "coef": self.model.coef_[0].tolist(),
            "intercept": float(self.model.intercept_[0]),
            "feature_names": ["coherence_score", "neighbor_score", "n_shifts", "entropy_coherence_score"],
        }
