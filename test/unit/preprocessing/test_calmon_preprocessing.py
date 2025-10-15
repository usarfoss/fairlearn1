# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import pytest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from fairlearn.preprocessing import CalmonPreprocessing


class TestCalmonPreprocessing:
    def test_smoke(self):
        """Simple smoke test."""
        X, y = make_classification(n_samples=100, n_features=4, random_state=42)
        sensitive_features = np.random.randint(0, 2, 100)
        
        # Combine sensitive features with X
        X_with_sensitive = np.column_stack([X, sensitive_features])
        
        preprocessor = CalmonPreprocessing(sensitive_feature_ids=[4])
        X_transformed = preprocessor.fit_transform(X_with_sensitive, y)
        
        assert X_transformed.shape == X_with_sensitive.shape
        
    def test_fit_transform(self):
        """Test fit and transform."""
        X, y = make_classification(n_samples=200, n_features=3, random_state=42)
        sensitive_features = np.random.randint(0, 2, 200)
        X_with_sensitive = np.column_stack([X, sensitive_features])
        
        preprocessor = CalmonPreprocessing(sensitive_feature_ids=[3])
        preprocessor.fit(X_with_sensitive, y)
        X_transformed = preprocessor.transform(X_with_sensitive)
        
        assert hasattr(preprocessor, 'sensitive_indices_')
        assert hasattr(preprocessor, 'non_sensitive_indices_')
        assert X_transformed.shape == X_with_sensitive.shape
        
    def test_in_pipeline(self):
        """Test usage in sklearn pipeline."""
        X, y = make_classification(n_samples=150, n_features=3, random_state=42)
        sensitive_features = np.random.randint(0, 2, 150)
        X_with_sensitive = np.column_stack([X, sensitive_features])
        
        pipeline = Pipeline([
            ('preprocessor', CalmonPreprocessing(sensitive_feature_ids=[3])),
            ('classifier', LogisticRegression())
        ])
        
        pipeline.fit(X_with_sensitive, y)
        y_pred = pipeline.predict(X_with_sensitive)
        
        assert len(y_pred) == len(y)