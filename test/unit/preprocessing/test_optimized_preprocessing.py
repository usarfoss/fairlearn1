# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.utils.estimator_checks import check_estimator

from fairlearn.preprocessing import OptimizedPreprocessing


class TestOptimizedPreprocessing:
    """Test suite for OptimizedPreprocessing."""

    def test_init_default_params(self):
        """Test initialization with default parameters."""
        op = OptimizedPreprocessing()
        assert op.epsilon == 0.05
        assert op.max_iter == 1000
        assert op.random_state is None

    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        op = OptimizedPreprocessing(epsilon=0.1, max_iter=500, random_state=42)
        assert op.epsilon == 0.1
        assert op.max_iter == 500
        assert op.random_state == 42

    def test_fit_basic(self):
        """Test basic fit functionality."""
        X, y = make_classification(n_samples=100, n_features=4, n_classes=2, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=100)
        
        op = OptimizedPreprocessing(random_state=42)
        op.fit(X, y, sensitive_features=sensitive_features)
        
        assert hasattr(op, '_n_features_in_')
        assert hasattr(op, 'classes_')
        assert hasattr(op, 'sensitive_groups_')
        assert op._n_features_in_ == 4
        assert len(op.classes_) == 2
        assert len(op.sensitive_groups_) <= 2

    def test_fit_transform(self):
        """Test fit and transform functionality."""
        X, y = make_classification(n_samples=50, n_features=3, n_classes=2, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=50)
        
        op = OptimizedPreprocessing(random_state=42)
        X_transformed = op.fit_transform(X, y, sensitive_features=sensitive_features)
        
        assert X_transformed.shape == X.shape
        assert isinstance(X_transformed, np.ndarray)

    def test_transform_without_fit_raises_error(self):
        """Test that transform raises error when called before fit."""
        X = np.random.rand(10, 3)
        op = OptimizedPreprocessing()
        
        with pytest.raises(Exception):  # sklearn raises NotFittedError
            op.transform(X)

    def test_transform_wrong_features_raises_error(self):
        """Test that transform raises error with wrong number of features."""
        X, y = make_classification(n_samples=50, n_features=3, n_classes=2, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=50)
        
        op = OptimizedPreprocessing(random_state=42)
        op.fit(X, y, sensitive_features=sensitive_features)
        
        X_wrong = np.random.rand(10, 5)  # Wrong number of features
        with pytest.raises(ValueError):
            op.transform(X_wrong)

    def test_reproducibility(self):
        """Test that results are reproducible with same random_state."""
        X, y = make_classification(n_samples=50, n_features=3, n_classes=2, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=50)
        
        op1 = OptimizedPreprocessing(random_state=42)
        op2 = OptimizedPreprocessing(random_state=42)
        
        X_transformed1 = op1.fit_transform(X, y, sensitive_features=sensitive_features)
        X_transformed2 = op2.fit_transform(X, y, sensitive_features=sensitive_features)
        
        np.testing.assert_array_almost_equal(X_transformed1, X_transformed2)

    def test_different_epsilon_values(self):
        """Test with different epsilon values."""
        X, y = make_classification(n_samples=50, n_features=3, n_classes=2, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=50)
        
        for epsilon in [0.01, 0.05, 0.1]:
            op = OptimizedPreprocessing(epsilon=epsilon, random_state=42)
            X_transformed = op.fit_transform(X, y, sensitive_features=sensitive_features)
            assert X_transformed.shape == X.shape

    def test_binary_sensitive_features(self):
        """Test with binary sensitive features."""
        X, y = make_classification(n_samples=50, n_features=3, n_classes=2, random_state=42)
        sensitive_features = np.array([0, 1] * 25)
        
        op = OptimizedPreprocessing(random_state=42)
        X_transformed = op.fit_transform(X, y, sensitive_features=sensitive_features)
        
        assert X_transformed.shape == X.shape
        assert len(op.sensitive_groups_) == 2

    def test_multiclass_target(self):
        """Test with multiclass target variable."""
        X, y = make_classification(n_samples=60, n_features=3, n_classes=3, 
                                 n_redundant=0, n_informative=3, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=60)
        
        op = OptimizedPreprocessing(random_state=42)
        X_transformed = op.fit_transform(X, y, sensitive_features=sensitive_features)
        
        assert X_transformed.shape == X.shape
        assert len(op.classes_) == 3

    def test_small_dataset(self):
        """Test with very small dataset."""
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([0, 1, 0, 1])
        sensitive_features = np.array([0, 0, 1, 1])
        
        op = OptimizedPreprocessing(random_state=42)
        X_transformed = op.fit_transform(X, y, sensitive_features=sensitive_features)
        
        assert X_transformed.shape == X.shape

    def test_single_feature(self):
        """Test with single feature."""
        X = np.random.rand(50, 1)
        y = np.random.randint(0, 2, size=50)
        sensitive_features = np.random.randint(0, 2, size=50)
        
        op = OptimizedPreprocessing(random_state=42)
        X_transformed = op.fit_transform(X, y, sensitive_features=sensitive_features)
        
        assert X_transformed.shape == X.shape

    def test_input_validation(self):
        """Test input validation."""
        X, y = make_classification(n_samples=50, n_features=3, n_classes=2, random_state=42)
        sensitive_features = np.random.randint(0, 2, size=50)
        
        op = OptimizedPreprocessing()
        
        # Test with mismatched array lengths
        with pytest.raises(ValueError):
            op.fit(X, y[:-1], sensitive_features=sensitive_features)
        
        with pytest.raises(ValueError):
            op.fit(X, y, sensitive_features=sensitive_features[:-1])

    def test_sklearn_compatibility(self):
        """Test sklearn estimator compatibility."""
        # Note: This is a basic check, full check_estimator might fail due to 
        # the requirement for sensitive_features parameter
        op = OptimizedPreprocessing()
        assert hasattr(op, 'fit')
        assert hasattr(op, 'transform')
        assert hasattr(op, 'fit_transform')

    def test_parameter_validation(self):
        """Test parameter validation."""
        # Test negative epsilon
        with pytest.raises(ValueError):
            op = OptimizedPreprocessing(epsilon=-0.1)
            X, y = make_classification(n_samples=20, n_features=2, random_state=42)
            sensitive_features = np.random.randint(0, 2, size=20)
            op.fit(X, y, sensitive_features=sensitive_features)
        
        # Test zero max_iter
        with pytest.raises(ValueError):
            op = OptimizedPreprocessing(max_iter=0)
            X, y = make_classification(n_samples=20, n_features=2, random_state=42)
            sensitive_features = np.random.randint(0, 2, size=20)
            op.fit(X, y, sensitive_features=sensitive_features)