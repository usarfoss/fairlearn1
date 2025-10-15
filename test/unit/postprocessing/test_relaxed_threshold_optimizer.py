# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import pytest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from fairlearn.postprocessing import RelaxedThresholdOptimizer
from fairlearn.metrics import equalized_odds_difference


class TestRelaxedThresholdOptimizer:
    def test_smoke(self):
        """Simple smoke test."""
        X, y = make_classification(n_samples=200, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, 200)
        
        estimator = LogisticRegression()
        postprocessor = RelaxedThresholdOptimizer(
            estimator=estimator,
            constraints="equalized_odds",
            tolerance=0.1
        )
        
        postprocessor.fit(X, y, sensitive_features=sensitive_features)
        y_pred = postprocessor.predict(X, sensitive_features=sensitive_features)
        
        assert len(y_pred) == len(y)
        
    def test_fallback_to_exact(self):
        """Test fallback to exact equality when tolerance is None."""
        X, y = make_classification(n_samples=200, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, 200)
        
        estimator = LogisticRegression()
        postprocessor = RelaxedThresholdOptimizer(
            estimator=estimator,
            constraints="equalized_odds",
            tolerance=None  # Should use exact equality
        )
        
        postprocessor.fit(X, y, sensitive_features=sensitive_features)
        y_pred = postprocessor.predict(X, sensitive_features=sensitive_features)
        
        assert len(y_pred) == len(y)
        
    def test_tolerance_effect(self):
        """Test that tolerance affects the solution."""
        X, y = make_classification(n_samples=500, n_features=4, random_state=42)
        X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
            X, y, sensitive_features, test_size=0.3, random_state=42
        )
        
        estimator = LogisticRegression()
        
        # Test with strict tolerance
        postprocessor_strict = RelaxedThresholdOptimizer(
            estimator=estimator,
            constraints="equalized_odds", 
            tolerance=0.05
        )
        postprocessor_strict.fit(X_train, y_train, sensitive_features=s_train)
        y_pred_strict = postprocessor_strict.predict(X_test, sensitive_features=s_test)
        
        # Test with relaxed tolerance
        postprocessor_relaxed = RelaxedThresholdOptimizer(
            estimator=estimator,
            constraints="equalized_odds",
            tolerance=0.2
        )
        postprocessor_relaxed.fit(X_train, y_train, sensitive_features=s_train)
        y_pred_relaxed = postprocessor_relaxed.predict(X_test, sensitive_features=s_test)
        
        # Predictions should be different with different tolerances
        assert not np.array_equal(y_pred_strict, y_pred_relaxed)