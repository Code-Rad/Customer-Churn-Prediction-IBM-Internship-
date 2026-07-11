"""
Feature selector — removes noise features after preprocessing.

Removes:
  1. Near-constant features (variance below threshold)
  2. Highly correlated duplicate pairs (keeps the higher-variance one)

Fit on training data only. Applied identically to test data.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Removes near-constant and highly-correlated features.

    Parameters
    ----------
    variance_threshold : float
        Features with variance below this value are dropped (default 0.001).
    correlation_threshold : float
        Of two features with |r| > this value, the lower-variance one is
        dropped (default 0.97).
    random_state : int
        Seed for reproducible correlation-matrix row sampling (default 42).
    correlation_sample_size : int
        Max rows sampled for the correlation matrix on large datasets (default 5000).
    """

    def __init__(
        self,
        variance_threshold: float = 0.001,
        correlation_threshold: float = 0.97,
        random_state: int = 42,
        correlation_sample_size: int = 5000,
    ) -> None:
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.random_state = random_state
        self.correlation_sample_size = correlation_sample_size

    def fit(self, X: np.ndarray, y=None) -> "FeatureSelector":
        """
        Identify features to keep.

        Args:
            X: Preprocessed numeric array (n_samples, n_features).
            y: Ignored.

        Returns:
            self
        """
        n_features = X.shape[1]

        # Step 1: Drop near-constant features
        variances = np.var(X, axis=0)
        keep_mask = variances > self.variance_threshold
        logger.info(
            f"FeatureSelector: dropped {(~keep_mask).sum()} near-constant features "
            f"(variance < {self.variance_threshold})"
        )

        # Step 2: Drop highly correlated duplicates
        # Work only on the surviving features
        active_idx = np.where(keep_mask)[0]
        if len(active_idx) > 1:
            X_active = X[:, active_idx]
            # Compute correlation matrix on sample for speed
            sample_size = min(self.correlation_sample_size, X.shape[0])
            rng = np.random.default_rng(self.random_state)
            sample_idx = rng.choice(X.shape[0], size=sample_size, replace=False)
            corr = np.corrcoef(X_active[sample_idx].T)
            corr = np.nan_to_num(corr, nan=0.0)

            drop_local = set()
            for i in range(len(active_idx)):
                if i in drop_local:
                    continue
                for j in range(i + 1, len(active_idx)):
                    if j in drop_local:
                        continue
                    if abs(corr[i, j]) > self.correlation_threshold:
                        # Drop the one with lower variance
                        vi = variances[active_idx[i]]
                        vj = variances[active_idx[j]]
                        drop_local.add(j if vi >= vj else i)

            for local_drop in drop_local:
                keep_mask[active_idx[local_drop]] = False

            logger.info(
                f"FeatureSelector: dropped {len(drop_local)} correlated features "
                f"(|r| > {self.correlation_threshold})"
            )

        self.keep_indices_: np.ndarray = np.where(keep_mask)[0]
        logger.info(
            f"FeatureSelector: {n_features} -> {len(self.keep_indices_)} features kept"
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "keep_indices_"):
            raise RuntimeError("Call fit() before transform().")
        return X[:, self.keep_indices_]

    def filter_names(self, feature_names: list[str]) -> list[str]:
        """Return the subset of feature_names corresponding to kept indices."""
        return [feature_names[i] for i in self.keep_indices_]

    def fit_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)
