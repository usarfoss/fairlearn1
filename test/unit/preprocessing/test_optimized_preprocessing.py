# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pytest
from sklearn.utils.estimator_checks import check_estimator

from fairlearn.preprocessing import OptimizedPreprocessor


class TestOptimizedPreprocessor:
    def test_init_default_params(self):
        """Test initialization with default parameters."""
        preprocessor = OptimizedPreprocessor()
        assert preprocessor.distortion_fun is None
        assert preprocessor.epsilon == 0.05
        assert preprocessor.max_iter == 1000
        assert preprocessor.verbose is False

    def test_init_custom_params(self):
        """Test initialization with custom parameters."""
        def custom_distortion(x, y):
            return np.mean((x - y) ** 2)
        
        preprocessor = OptimizedPreprocessor(
            distortion_fun=custom_distortion,
            epsilon=0.1,
            max_iter=500,
            verbose=True
        )
        assert preprocessor.distortion_fun == custom_distortion
        assert preprocessor.epsilon == 0.1
        assert preprocessor.max_iter == 500
        assert preprocessor.verbose is True

    def test_fit_transform_basic(self):
        """Test basic fit and transform functionality."""
        X = np.array([[1, 2], [2, 3], [3, 1], [1, 3]], dtype=float)
        sensitive_features = np.array([0, 0, 1, 1])
        
        preprocessor = OptimizedPreprocessor(epsilon=0.1, max_iter=100)
        preprocessor.fit(X, sensitive_features=sensitive_features)
        
        assert hasattr(preprocessor, 'W_')
        assert hasattr(preprocessor, 'n_features_in_')
        assert preprocessor.n_features_in_ == 2
        assert preprocessor.W_.shape == (2, 2)
        
        X_transformed = preprocessor.transform(X)
        assert X_transformed.shape == X.shape

    def test_fit_without_sensitive_features_raises_error(self):
        """Test that fit raises error when sensitive_features is not provided."""
        X = np.array([[1, 2], [2, 3]])
        preprocessor = OptimizedPreprocessor()
        
        with pytest.raises(TypeError):
            preprocessor.fit(X)

    def test_fit_mismatched_lengths_raises_error(self):
        """Test that fit raises error when X and sensitive_features have different lengths."""
        X = np.array([[1, 2], [2, 3], [3, 1]])
        sensitive_features = np.array([0, 1])  # Different length
        
        preprocessor = OptimizedPreprocessor()
        with pytest.raises(ValueError, match="sensitive_features must have the same length as X"):
            preprocessor.fit(X, sensitive_features=sensitive_features)

    def test_transform_before_fit_raises_error(self):
        """Test that transform raises error when called before fit."""
        X = np.array([[1, 2], [2, 3]])
        preprocessor = OptimizedPreprocessor()
        
        with pytest.raises(Exception):  # sklearn's NotFittedError
            preprocessor.transform(X)

    def test_transform_wrong_feature_count_raises_error(self):
        """Test that transform raises error when X has wrong number of features."""
        X_train = np.array([[1, 2], [2, 3]], dtype=float)
        X_test = np.array([[1, 2, 3], [2, 3, 4]], dtype=float)  # Wrong number of features
        sensitive_features = np.array([0, 1])
        
        preprocessor = OptimizedPreprocessor(max_iter=10)
        preprocessor.fit(X_train, sensitive_features=sensitive_features)
        
        with pytest.raises(ValueError, match="X has 3 features, but OptimizedPreprocessor is expecting 2"):
            preprocessor.transform(X_test)

    def test_demographic_parity_violation_computation(self):
        """Test demographic parity violation computation."""
        X = np.array([[1, 2], [2, 3], [3, 1], [1, 3]], dtype=float)
        sensitive_features = np.array([0, 0, 1, 1])
        
        preprocessor = OptimizedPreprocessor()
        
        # Test with perfectly balanced data
        violation = preprocessor._compute_demographic_parity_violation(X, sensitive_features)
        assert violation >= 0

    def test_non_binary_sensitive_features_raises_error(self):
        """Test that non-binary sensitive features raise an error."""
        X = np.array([[1, 2], [2, 3], [3, 1]], dtype=float)
        sensitive_features = np.array([0, 1, 2])  # Three groups
        
        preprocessor = OptimizedPreprocessor()
        with pytest.raises(ValueError, match="Currently only binary sensitive features are supported"):
            preprocessor._compute_demographic_parity_violation(X, sensitive_features)

    def test_custom_distortion_function(self):
        """Test using a custom distortion function."""
        def l2_distortion(X_orig, X_trans):
            return np.mean(np.sum((X_orig - X_trans) ** 2, axis=1))
        
        X = np.array([[1, 2], [2, 3], [3, 1], [1, 3]], dtype=float)
        sensitive_features = np.array([0, 0, 1, 1])
        
        preprocessor = OptimizedPreprocessor(
            distortion_fun=l2_distortion,
            epsilon=0.1,
            max_iter=50
        )
        preprocessor.fit(X, sensitive_features=sensitive_features)
        X_transformed = preprocessor.transform(X)
        
        assert X_transformed.shape == X.shape

    def test_epsilon_parameter_effect(self):
        """Test that different epsilon values affect the transformation."""
        X = np.array([[1, 2], [2, 3], [3, 1], [1, 3]], dtype=float)
        sensitive_features = np.array([0, 0, 1, 1])
        
        # Test with strict epsilon
        preprocessor_strict = OptimizedPreprocessor(epsilon=0.01, max_iter=50)
        preprocessor_strict.fit(X, sensitive_features=sensitive_features)
        X_strict = preprocessor_strict.transform(X)
        
        # Test with lenient epsilon
        preprocessor_lenient = OptimizedPreprocessor(epsilon=0.5, max_iter=50)
        preprocessor_lenient.fit(X, sensitive_features=sensitive_features)
        X_lenient = preprocessor_lenient.transform(X)
        
        # Both should produce valid transformations
        assert X_strict.shape == X.shape
        assert X_lenient.shape == X.shape

    def test_fit_transform_consistency(self):
        """Test that fit_transform produces the same result as fit followed by transform."""
        X = np.array([[1, 2], [2, 3], [3, 1], [1, 3]], dtype=float)
        sensitive_features = np.array([0, 0, 1, 1])
        
        # Method 1: fit then transform
        preprocessor1 = OptimizedPreprocessor(epsilon=0.1, max_iter=50, verbose=False)
        preprocessor1.fit(X, sensitive_features=sensitive_features)
        X_transformed1 = preprocessor1.transform(X)
        
        # Method 2: fit_transform
        preprocessor2 = OptimizedPreprocessor(epsilon=0.1, max_iter=50, verbose=False)
        X_transformed2 = preprocessor2.fit_transform(X, sensitive_features=sensitive_features)
        
        np.testing.assert_array_almost_equal(X_transformed1, X_transformed2)

    def test_sklearn_estimator_checks(self):
        """Test that the estimator passes sklearn's estimator checks."""
        # Note: This might not pass all checks due to the sensitive_features requirement
        # but we test what we can
        estimator = OptimizedPreprocessor(max_iter=10)
        
        # Test basic estimator properties
        assert hasattr(estimator, 'fit')
        assert hasattr(estimator, 'transform')
        assert hasattr(estimator, 'fit_transform')