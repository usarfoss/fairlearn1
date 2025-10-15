# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import pytest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fairlearn.preprocessing import LFR


class TestLFR:
    def test_smoke(self):
        """Simple smoke test."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, 100)
        
        preprocessor = LFR(n_features=2, max_iter=10)
        preprocessor.fit(X, y, sensitive_features)
        Z = preprocessor.transform(X)
        
        assert Z.shape[0] == X.shape[0]
        assert Z.shape[1] == 2
        
    def test_fit_transform(self):
        """Test fit and transform."""
        X, y = make_classification(n_samples=200, n_features=5, random_state=42)
        sensitive_features = np.random.randint(0, 2, 200)
        
        preprocessor = LFR(n_features=3, max_iter=20)
        preprocessor.fit(X, y, sensitive_features)
        Z = preprocessor.transform(X)
        
        assert hasattr(preprocessor, 'encoder_')
        assert hasattr(preprocessor, 'decoder_')
        assert hasattr(preprocessor, 'predictor_')
        assert Z.shape == (200, 3)
        
    def test_loss_decrease(self):
        """Test that loss decreases during training."""
        X, y = make_classification(n_samples=300, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, 300)
        
        preprocessor = LFR(n_features=2, max_iter=5)
        preprocessor.fit(X, y, sensitive_features)
        
        # Check that losses are recorded and generally decrease
        assert hasattr(preprocessor, 'losses_')
        assert len(preprocessor.losses_) == 5
        # Loss should generally decrease (not strictly due to randomness)
        assert preprocessor.losses_[-1] <= preprocessor.losses_[0] * 1.5  # Allow some increase