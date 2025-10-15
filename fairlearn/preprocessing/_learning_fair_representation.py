import numpy as np
from fairlearn.preprocessing import BasePreprocessor

class LearningFairRepresentation(BasePreprocessor):
    def __init__(self, k=5, Ax=0.01, Az=50.0, Azx=0.1, max_iter=500):
        super().__init__()
        self.k = k
        self.Ax = Ax
        self.Az = Az
        self.Azx = Azx
        self.max_iter = max_iter
        self.W = None

    def fit(self, X, y, sensitive_features):
        X = np.array(X)
        y = np.array(y)
        sensitive_features = np.array(sensitive_features)
        
        n_samples, n_features = X.shape
        self.W = np.random.randn(n_features, self.k) * 0.01
        
        for _ in range(self.max_iter):
            Z = X @ self.W
            grad = self.Ax * X.T @ (X @ self.W - Z) + self.Az * self.W + self.Azx * X.T @ sensitive_features.reshape(-1, 1)
            self.W -= 0.01 * grad
        
        return self

    def transform(self, X):
        X = np.array(X)
        return X @ self.W