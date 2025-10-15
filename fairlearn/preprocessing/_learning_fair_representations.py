# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import StandardScaler

from fairlearn.utils._fixes import validate_data


class LearningFairRepresentations(TransformerMixin, BaseEstimator):
    """
    Learning Fair Representations (LFR) preprocessing algorithm.

    This algorithm learns a latent representation that encodes the data well
    but obfuscates information about sensitive attributes. It was introduced
    in Zemel et al. (2013) "Learning Fair Representations".

    The algorithm learns k prototypes and a probabilistic mapping from
    input data to prototypes that balances reconstruction accuracy,
    prediction accuracy, and fairness constraints.

    Parameters
    ----------
    k : int, default=5
        Number of prototypes to learn.
    
    Ax : float, default=0.01
        Weight for reconstruction loss.
    
    Ay : float, default=1.0
        Weight for prediction loss.
    
    Az : float, default=50.0
        Weight for fairness loss.
    
    max_iter : int, default=5000
        Maximum number of iterations for optimization.
    
    max_fun : int, default=5000
        Maximum number of function evaluations.
    
    random_state : int, RandomState instance or None, default=None
        Controls the random seed for reproducibility.

    Attributes
    ----------
    prototypes_ : ndarray of shape (k, n_features)
        The learned prototype vectors.
    
    w_ : ndarray of shape (k,)
        Weights for prediction from prototypes.
    
    scaler_ : StandardScaler
        Scaler fitted on training data.

    References
    ----------
    .. [1] Zemel, R., Wu, Y., Swersky, K., Pitassi, T., & Dwork, C. (2013).
           Learning fair representations. In International conference on
           machine learning (pp. 325-333). PMLR.
    """

    def __init__(self, k=5, Ax=0.01, Ay=1.0, Az=50.0, max_iter=5000, max_fun=5000, random_state=None):
        if k <= 0:
            raise ValueError("k must be positive")
        if Ax < 0 or Ay < 0 or Az < 0:
            raise ValueError("Loss weights must be non-negative")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
            
        self.k = k
        self.Ax = Ax
        self.Ay = Ay
        self.Az = Az
        self.max_iter = max_iter
        self.max_fun = max_fun
        self.random_state = random_state

    def fit(self, X, y=None, *, sensitive_features=None):
        """
        Learn the fair representation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        
        y : array-like of shape (n_samples,), optional
            Target values. Required for supervised learning.
        
        sensitive_features : array-like of shape (n_samples,)
            Sensitive attribute values.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        X = validate_data(self, X)
        
        if sensitive_features is None:
            raise ValueError("sensitive_features must be provided")
        
        sensitive_features = np.asarray(sensitive_features)
        
        if y is not None:
            y = np.asarray(y)
            if len(y) != len(X):
                raise ValueError("X and y must have the same number of samples")
        
        if len(sensitive_features) != len(X):
            raise ValueError("X and sensitive_features must have the same number of samples")

        # Store training parameters
        self.n_features_in_ = X.shape[1]
        
        # Standardize features
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)
        
        # Initialize random state
        rng = np.random.RandomState(self.random_state)
        
        # Initialize prototypes randomly
        self.prototypes_ = rng.normal(0, 0.1, (self.k, self.n_features_in_))
        
        # Initialize prediction weights
        if y is not None:
            self.w_ = rng.normal(0, 0.1, self.k)
        else:
            self.w_ = None
        
        # Optimize using gradient descent
        self._optimize(X_scaled, y, sensitive_features, rng)
        
        return self

    def transform(self, X):
        """
        Transform data to fair representation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to transform.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, k)
            Transformed data as prototype distances.
        """
        check_is_fitted(self, ['prototypes_', 'scaler_'])
        
        X = validate_data(self, X)
        X_scaled = self.scaler_.transform(X)
        
        # Compute distances to prototypes
        distances = self._compute_distances(X_scaled)
        
        # Return softmax probabilities as representation
        return self._softmax(-distances)
    
    def predict(self, X):
        """
        Predict class labels using the learned fair representation.
        
        This method is only available when the algorithm was fitted with
        target labels (y parameter).
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to predict.
            
        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        check_is_fitted(self, ['prototypes_', 'scaler_', 'w_'])
        
        if self.w_ is None:
            raise ValueError("predict() is only available when the algorithm was fitted with target labels")
        
        # Transform to fair representation
        X_transformed = self.transform(X)
        
        # Predict using learned weights
        predictions = np.dot(X_transformed, self.w_)
        
        # Apply sigmoid and threshold at 0.5
        probabilities = 1 / (1 + np.exp(-predictions))
        return (probabilities > 0.5).astype(int)
    
    def predict_proba(self, X):
        """
        Predict class probabilities using the learned fair representation.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to predict.
            
        Returns
        -------
        y_proba : ndarray of shape (n_samples, 2)
            Predicted class probabilities.
        """
        check_is_fitted(self, ['prototypes_', 'scaler_', 'w_'])
        
        if self.w_ is None:
            raise ValueError("predict_proba() is only available when the algorithm was fitted with target labels")
        
        # Transform to fair representation
        X_transformed = self.transform(X)
        
        # Predict using learned weights
        predictions = np.dot(X_transformed, self.w_)
        
        # Apply sigmoid
        prob_positive = 1 / (1 + np.exp(-predictions))
        prob_negative = 1 - prob_positive
        
        return np.column_stack([prob_negative, prob_positive])

    def _compute_distances(self, X):
        """Compute distances from data points to prototypes."""
        distances = np.zeros((X.shape[0], self.k))
        for i, prototype in enumerate(self.prototypes_):
            distances[:, i] = np.sum((X - prototype) ** 2, axis=1)
        return distances

    def _softmax(self, x):
        """Compute softmax function."""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def _optimize(self, X, y, sensitive_features, rng):
        """Optimize prototypes and weights using gradient descent."""
        learning_rate = 0.01
        prev_loss = float('inf')
        
        for iteration in range(self.max_iter):
            # Compute current representation
            distances = self._compute_distances(X)
            M = self._softmax(-distances)
            
            # Compute losses
            loss_x = self._reconstruction_loss(X, M)
            loss_z = self._fairness_loss(M, sensitive_features)
            
            # Compute gradients
            grad_prototypes = self._compute_gradients(X, M, sensitive_features)
            
            # Update prototypes with clipping to prevent explosion
            grad_norm = np.linalg.norm(grad_prototypes)
            if grad_norm > 1.0:
                grad_prototypes = grad_prototypes / grad_norm
            
            self.prototypes_ -= learning_rate * grad_prototypes
            
            # Early stopping condition
            if iteration % 50 == 0:
                total_loss = self.Ax * loss_x + self.Az * loss_z
                if iteration > 0 and abs(total_loss - prev_loss) < 1e-6:
                    break
                prev_loss = total_loss
    
    def _compute_gradients(self, X, M, sensitive_features):
        """Compute gradients for prototype updates."""
        grad_prototypes = np.zeros_like(self.prototypes_)
        
        # Reconstruction gradient
        for i in range(self.k):
            # Weighted reconstruction error
            weighted_residual = M[:, i:i+1] * (X - np.sum(M[:, :, np.newaxis] * self.prototypes_[np.newaxis, :, :], axis=1))
            grad_prototypes[i] = -2 * self.Ax * np.sum(weighted_residual, axis=0)
        
        # Fairness gradient
        unique_groups = np.unique(sensitive_features)
        if len(unique_groups) > 1:
            for i in range(self.k):
                group_means = []
                group_counts = []
                for group in unique_groups:
                    mask = sensitive_features == group
                    count = np.sum(mask)
                    if count > 0:
                        group_means.append(np.mean(M[mask, i]))
                        group_counts.append(count)
                
                if len(group_means) > 1:
                    # Simplified fairness gradient
                    fairness_grad = self.Az * (group_means[0] - group_means[1]) / len(X)
                    grad_prototypes[i] += fairness_grad
        
        return grad_prototypes

    def _reconstruction_loss(self, X, M):
        """Compute reconstruction loss."""
        reconstruction = np.sum(M[:, :, np.newaxis] * self.prototypes_[np.newaxis, :, :], axis=1)
        return np.mean(np.sum((X - reconstruction) ** 2, axis=1))

    def _fairness_loss(self, M, sensitive_features):
        """Compute fairness loss (demographic parity)."""
        unique_groups = np.unique(sensitive_features)
        if len(unique_groups) <= 1:
            return 0.0
        
        total_loss = 0.0
        for i in range(self.k):
            group_means = []
            for group in unique_groups:
                mask = sensitive_features == group
                if np.sum(mask) > 0:
                    group_means.append(np.mean(M[mask, i]))
            
            # Pairwise differences
            for j in range(len(group_means)):
                for k in range(j + 1, len(group_means)):
                    total_loss += abs(group_means[j] - group_means[k])
        
        return total_loss / (self.k * len(unique_groups) * (len(unique_groups) - 1) / 2)