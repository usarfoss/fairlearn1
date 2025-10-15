# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError

from fairlearn.preprocessing import LearningFairRepresentations


class TestLearningFairRepresentations:
    """Test suite for LearningFairRepresentations."""

    def test_init_default_parameters(self):
        """Test initialization with default parameters."""
        lfr = LearningFairRepresentations()
        assert lfr.k == 5
        assert lfr.Ax == 0.01
        assert lfr.Ay == 1.0
        assert lfr.Az == 50.0
        assert lfr.max_iter == 5000
        assert lfr.max_fun == 5000
        assert lfr.random_state is None

    def test_init_custom_parameters(self):
        """Test initialization with custom parameters."""
        lfr = LearningFairRepresentations(
            k=3, Ax=0.1, Ay=2.0, Az=10.0, max_iter=100, random_state=42
        )
        assert lfr.k == 3
        assert lfr.Ax == 0.1
        assert lfr.Ay == 2.0
        assert lfr.Az == 10.0
        assert lfr.max_iter == 100
        assert lfr.random_state == 42

    def test_fit_without_sensitive_features_raises_error(self):
        """Test that fit raises error when sensitive_features is None."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        lfr = LearningFairRepresentations(random_state=42)
        
        with pytest.raises(ValueError, match="sensitive_features must be provided"):
            lfr.fit(X, y)

    def test_fit_with_mismatched_lengths_raises_error(self):
        """Test that fit raises error when X and sensitive_features have different lengths."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=50)  # Wrong size
        lfr = LearningFairRepresentations(random_state=42)
        
        with pytest.raises(ValueError, match="X and sensitive_features must have the same number of samples"):
            lfr.fit(X, y, sensitive_features=sensitive_features)

    def test_fit_with_mismatched_y_length_raises_error(self):
        """Test that fit raises error when X and y have different lengths."""
        X, _ = make_classification(n_samples=100, n_features=4, random_state=42)
        y = np.random.randint(0, 2, size=50)  # Wrong size
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(random_state=42)
        
        with pytest.raises(ValueError, match="X and y must have the same number of samples"):
            lfr.fit(X, y, sensitive_features=sensitive_features)

    def test_fit_basic_functionality(self):
        """Test basic fit functionality."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        result = lfr.fit(X, y, sensitive_features=sensitive_features)
        
        # Check that fit returns self
        assert result is lfr
        
        # Check that required attributes are set
        assert hasattr(lfr, 'prototypes_')
        assert hasattr(lfr, 'scaler_')
        assert hasattr(lfr, 'n_features_in_')
        assert hasattr(lfr, 'w_')
        
        # Check shapes
        assert lfr.prototypes_.shape == (3, 4)
        assert lfr.n_features_in_ == 4
        assert lfr.w_.shape == (3,)

    def test_fit_without_y(self):
        """Test fit functionality without target variable."""
        X, _ = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        result = lfr.fit(X, sensitive_features=sensitive_features)
        
        # Check that fit returns self
        assert result is lfr
        
        # Check that required attributes are set
        assert hasattr(lfr, 'prototypes_')
        assert hasattr(lfr, 'scaler_')
        assert hasattr(lfr, 'n_features_in_')
        
        # Check that w_ is None when no y is provided
        assert lfr.w_ is None

    def test_transform_not_fitted_raises_error(self):
        """Test that transform raises error when not fitted."""
        X, _ = make_classification(n_samples=100, n_features=4, random_state=42)
        lfr = LearningFairRepresentations()
        
        with pytest.raises(NotFittedError):
            lfr.transform(X)

    def test_transform_basic_functionality(self):
        """Test basic transform functionality."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        lfr.fit(X, y, sensitive_features=sensitive_features)
        X_transformed = lfr.transform(X)
        
        # Check output shape
        assert X_transformed.shape == (100, 3)
        
        # Check that probabilities sum to 1 (approximately)
        row_sums = np.sum(X_transformed, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, rtol=1e-10)
        
        # Check that all values are non-negative
        assert np.all(X_transformed >= 0)

    def test_transform_different_data(self):
        """Test transform on different data than training."""
        X_train, y_train = make_classification(n_samples=100, n_features=4, random_state=42)
        X_test, _ = make_classification(n_samples=50, n_features=4, random_state=123)
        sensitive_features = np.random.randint(0, 2, size=100)
        
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        lfr.fit(X_train, y_train, sensitive_features=sensitive_features)
        X_transformed = lfr.transform(X_test)
        
        # Check output shape
        assert X_transformed.shape == (50, 3)
        
        # Check that probabilities sum to 1 (approximately)
        row_sums = np.sum(X_transformed, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, rtol=1e-10)

    def test_fit_transform(self):
        """Test fit_transform method."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        X_transformed = lfr.fit_transform(X, y, sensitive_features=sensitive_features)
        
        # Check output shape
        assert X_transformed.shape == (100, 3)
        
        # Check that probabilities sum to 1 (approximately)
        row_sums = np.sum(X_transformed, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, rtol=1e-10)

    def test_reproducibility_with_random_state(self):
        """Test that results are reproducible with fixed random_state."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        
        lfr1 = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        lfr2 = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        X_transformed1 = lfr1.fit_transform(X, y, sensitive_features=sensitive_features)
        X_transformed2 = lfr2.fit_transform(X, y, sensitive_features=sensitive_features)
        
        np.testing.assert_allclose(X_transformed1, X_transformed2)

    def test_single_group_sensitive_feature(self):
        """Test behavior with single group in sensitive features."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.zeros(100)  # All same group
        
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        # Should not raise error
        lfr.fit(X, y, sensitive_features=sensitive_features)
        X_transformed = lfr.transform(X)
        
        assert X_transformed.shape == (100, 3)

    def test_multiple_groups_sensitive_feature(self):
        """Test behavior with multiple groups in sensitive features."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 3, size=100)  # 3 groups
        
        lfr = LearningFairRepresentations(k=3, max_iter=10, random_state=42)
        
        # Should not raise error
        lfr.fit(X, y, sensitive_features=sensitive_features)
        X_transformed = lfr.transform(X)
        
        assert X_transformed.shape == (100, 3)

    def test_small_dataset(self):
        """Test behavior with small dataset."""
        X = np.random.randn(10, 3)
        y = np.random.randint(0, 2, size=10)
        sensitive_features = np.random.randint(0, 2, size=10)
        
        lfr = LearningFairRepresentations(k=2, max_iter=5, random_state=42)
        
        # Should not raise error
        lfr.fit(X, y, sensitive_features=sensitive_features)
        X_transformed = lfr.transform(X)
        
        assert X_transformed.shape == (10, 2)

    def test_parameter_validation(self):
        """Test parameter validation."""
        # Test negative k
        with pytest.raises(ValueError, match="k must be positive"):
            LearningFairRepresentations(k=-1)
        
        # Test zero k
        with pytest.raises(ValueError, match="k must be positive"):
            LearningFairRepresentations(k=0)
        
        # Test negative loss weights
        with pytest.raises(ValueError, match="Loss weights must be non-negative"):
            LearningFairRepresentations(Ax=-0.1)
        
        with pytest.raises(ValueError, match="Loss weights must be non-negative"):
            LearningFairRepresentations(Ay=-1.0)
        
        with pytest.raises(ValueError, match="Loss weights must be non-negative"):
            LearningFairRepresentations(Az=-10.0)
        
        # Test negative max_iter
        with pytest.raises(ValueError, match="max_iter must be positive"):
            LearningFairRepresentations(max_iter=-1)
        
        with pytest.raises(ValueError, match="max_iter must be positive"):
            LearningFairRepresentations(max_iter=0)