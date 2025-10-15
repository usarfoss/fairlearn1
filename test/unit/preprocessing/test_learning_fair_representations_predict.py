# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError

from fairlearn.preprocessing import LearningFairRepresentations


class TestLearningFairRepresentationsPredict:
    """Test suite for LearningFairRepresentations prediction methods."""

    def test_predict_not_fitted_raises_error(self):
        """Test that predict raises error when not fitted."""
        X, _ = make_classification(n_samples=100, n_features=4, random_state=42)
        lfr = LearningFairRepresentations()
        
        with pytest.raises(NotFittedError):
            lfr.predict(X)

    def test_predict_without_y_raises_error(self):
        """Test that predict raises error when fitted without target labels."""
        X, _ = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        lfr.fit(X, sensitive_features=sensitive_features)  # No y provided
        
        with pytest.raises(ValueError, match="predict\\(\\) is only available when the algorithm was fitted with target labels"):
            lfr.predict(X)

    def test_predict_basic_functionality(self):
        """Test basic predict functionality."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        lfr.fit(X, y, sensitive_features=sensitive_features)
        y_pred = lfr.predict(X)
        
        # Check output shape and type
        assert y_pred.shape == (100,)
        assert y_pred.dtype == int
        
        # Check that predictions are binary
        assert np.all(np.isin(y_pred, [0, 1]))

    def test_predict_proba_basic_functionality(self):
        """Test basic predict_proba functionality."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        lfr.fit(X, y, sensitive_features=sensitive_features)
        y_proba = lfr.predict_proba(X)
        
        # Check output shape
        assert y_proba.shape == (100, 2)
        
        # Check that probabilities sum to 1
        row_sums = np.sum(y_proba, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, rtol=1e-10)
        
        # Check that all values are between 0 and 1
        assert np.all(y_proba >= 0)
        assert np.all(y_proba <= 1)

    def test_predict_consistency_with_proba(self):
        """Test that predict is consistent with predict_proba."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        lfr.fit(X, y, sensitive_features=sensitive_features)
        y_pred = lfr.predict(X)
        y_proba = lfr.predict_proba(X)
        
        # Check that predict is consistent with predict_proba > 0.5
        expected_pred = (y_proba[:, 1] > 0.5).astype(int)
        np.testing.assert_array_equal(y_pred, expected_pred)

    def test_predict_proba_without_y_raises_error(self):
        """Test that predict_proba raises error when fitted without target labels."""
        X, _ = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        lfr.fit(X, sensitive_features=sensitive_features)  # No y provided
        
        with pytest.raises(ValueError, match="predict_proba\\(\\) is only available when the algorithm was fitted with target labels"):
            lfr.predict_proba(X)