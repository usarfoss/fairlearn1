# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from fairlearn.utils._fixes import validate_data


class OptimizedPreprocessing(TransformerMixin, BaseEstimator):
    """
    Optimized preprocessing algorithm for discrimination prevention.
    
    This algorithm implements the method described in "Optimized Pre-Processing for 
    Discrimination Prevention" by Calmon et al. It transforms the dataset to achieve
    demographic parity while limiting individual distortions.
    
    The algorithm works by finding an optimal probabilistic transformation that maps
    the original data distribution to a new distribution that satisfies fairness
    constraints while minimizing the expected individual distortion.
    
    Parameters
    ----------
    epsilon : float, default=0.05
        Fairness constraint parameter. Smaller values enforce stricter fairness.
    
    max_iter : int, default=1000
        Maximum number of iterations for the optimization algorithm.
    
    random_state : int, RandomState instance or None, default=None
        Controls the random seed for reproducibility.
    
    References
    ----------
    Calmon, F., Wei, D., Vinzamuri, B., Ramamurthy, K. N., & Varshney, K. R. (2017).
    Optimized pre-processing for discrimination prevention. In Advances in neural
    information processing systems (pp. 3992-4001).
    """
    
    def __init__(self, *, epsilon=0.05, max_iter=1000, random_state=None):
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.random_state = random_state
        
        # Parameter validation
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
    
    def fit(self, X, y, *, sensitive_features):
        """
        Learn the optimal transformation for the given dataset.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        y : array-like of shape (n_samples,)
            The target values.
        sensitive_features : array-like of shape (n_samples,)
            The sensitive feature values.
            
        Returns
        -------
        self : object
            Returns the instance itself.
        """
        X = validate_data(self, X)
        y = np.asarray(y)
        sensitive_features = np.asarray(sensitive_features)
        
        # Input validation
        if len(y) != X.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        if len(sensitive_features) != X.shape[0]:
            raise ValueError("X and sensitive_features must have the same number of samples")
        
        # Store fitted parameters
        self._n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        self.sensitive_groups_ = np.unique(sensitive_features)
        
        # Set random state
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # Learn optimal transformation
        self._learn_transformation(X, y, sensitive_features)
        
        return self
    
    def _learn_transformation(self, X, y, sensitive_features):
        """Learn the optimal probabilistic transformation."""
        n_samples, n_features = X.shape
        
        # Create joint distribution representation
        self._create_joint_distribution(X, y, sensitive_features)
        
        # Solve optimization problem
        self._solve_optimization()
    
    def _create_joint_distribution(self, X, y, sensitive_features):
        """Create discrete joint distribution from continuous data."""
        # Discretize continuous features for tractable optimization
        n_bins = min(10, len(np.unique(X, axis=0)))
        
        # Store original data for transformation
        self.X_original_ = X.copy()
        self.y_original_ = y.copy()
        self.sensitive_original_ = sensitive_features.copy()
        
        # Create discrete states
        self._discretize_features(X, n_bins)
        
        # Compute empirical distribution
        self._compute_empirical_distribution(y, sensitive_features)
    
    def _discretize_features(self, X, n_bins):
        """Discretize continuous features into bins."""
        self.feature_bins_ = []
        self.X_discrete_ = np.zeros_like(X, dtype=int)
        
        for i in range(X.shape[1]):
            if len(np.unique(X[:, i])) <= n_bins:
                # Already discrete or few unique values
                unique_vals = np.unique(X[:, i])
                bins = np.append(unique_vals, unique_vals[-1] + 1)
            else:
                # Create quantile-based bins
                _, bins = np.histogram(X[:, i], bins=n_bins)
            
            self.feature_bins_.append(bins)
            self.X_discrete_[:, i] = np.digitize(X[:, i], bins) - 1
    
    def _compute_empirical_distribution(self, y, sensitive_features):
        """Compute empirical joint distribution P(X,Y,S)."""
        # Create unique states
        states = []
        for i in range(len(self.X_discrete_)):
            state = tuple(list(self.X_discrete_[i]) + [y[i], sensitive_features[i]])
            states.append(state)
        
        unique_states, counts = np.unique(states, axis=0, return_counts=True)
        self.states_ = unique_states
        self.empirical_dist_ = counts / len(states)
    
    def _solve_optimization(self):
        """Solve the constrained optimization problem."""
        n_states = len(self.states_)
        
        # Initialize transformation probabilities
        # P(X',Y',S'|X,Y,S) - for simplicity, start with identity
        initial_probs = np.eye(n_states).flatten()
        
        # Define constraints for fairness
        constraints = self._create_fairness_constraints()
        
        # Define bounds (probabilities must be non-negative and sum to 1)
        bounds = [(0, 1) for _ in range(len(initial_probs))]
        
        # Solve optimization
        result = minimize(
            self._objective_function,
            initial_probs,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': self.max_iter}
        )
        
        # Store transformation matrix
        self.transformation_probs_ = result.x.reshape(n_states, n_states)
    
    def _objective_function(self, probs):
        """Objective function: minimize expected distortion."""
        probs = probs.reshape(len(self.states_), len(self.states_))
        
        # Compute expected distortion (simplified)
        distortion = 0
        for i, state_i in enumerate(self.states_):
            for j, state_j in enumerate(self.states_):
                # Simple L2 distortion between states
                dist = np.sum((np.array(state_i[:-2]) - np.array(state_j[:-2]))**2)
                distortion += self.empirical_dist_[i] * probs[i, j] * dist
        
        return distortion
    
    def _create_fairness_constraints(self):
        """Create fairness constraints for demographic parity."""
        constraints = []
        
        # Probability constraints: each row sums to 1
        for i in range(len(self.states_)):
            def make_constraint(idx):
                def constraint(probs):
                    probs = probs.reshape(len(self.states_), len(self.states_))
                    return np.sum(probs[idx, :]) - 1
                return constraint
            
            constraints.append({
                'type': 'eq',
                'fun': make_constraint(i)
            })
        
        # Demographic parity constraint (simplified)
        def fairness_constraint(probs):
            probs = probs.reshape(len(self.states_), len(self.states_))
            
            # Compute P(Y'=1|S'=0) and P(Y'=1|S'=1)
            prob_y1_s0 = 0
            prob_y1_s1 = 0
            prob_s0 = 0
            prob_s1 = 0
            
            for i, state_i in enumerate(self.states_):
                for j, state_j in enumerate(self.states_):
                    if state_j[-1] == 0:  # S' = 0
                        prob_s0 += self.empirical_dist_[i] * probs[i, j]
                        if state_j[-2] == 1:  # Y' = 1
                            prob_y1_s0 += self.empirical_dist_[i] * probs[i, j]
                    elif state_j[-1] == 1:  # S' = 1
                        prob_s1 += self.empirical_dist_[i] * probs[i, j]
                        if state_j[-2] == 1:  # Y' = 1
                            prob_y1_s1 += self.empirical_dist_[i] * probs[i, j]
            
            # Avoid division by zero
            if prob_s0 > 1e-10 and prob_s1 > 1e-10:
                return abs(prob_y1_s0/prob_s0 - prob_y1_s1/prob_s1) - self.epsilon
            return 0
        
        constraints.append({
            'type': 'ineq',
            'fun': fairness_constraint
        })
        
        return constraints
    
    def transform(self, X):
        """
        Transform the input data using the learned transformation.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples to transform.
            
        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
            The transformed input samples.
        """
        check_is_fitted(self, ['transformation_probs_', '_n_features_in_'])
        
        X = validate_data(self, X)
        if X.shape[1] != self._n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {self.__class__.__name__} "
                f"is expecting {self._n_features_in_} features as input"
            )
        
        # Apply probabilistic transformation
        return self._apply_transformation(X)
    
    def _apply_transformation(self, X):
        """Apply the learned probabilistic transformation."""
        X_transformed = X.copy()
        
        # Discretize input data using learned bins
        X_discrete = np.zeros_like(X, dtype=int)
        for i in range(X.shape[1]):
            X_discrete[:, i] = np.digitize(X[:, i], self.feature_bins_[i]) - 1
        
        # For each sample, apply transformation based on learned probabilities
        for i in range(len(X)):
            # Find closest state in training data
            sample_state = tuple(X_discrete[i])
            
            # Find matching or closest state
            closest_idx = 0
            min_dist = float('inf')
            for j, state in enumerate(self.states_):
                state_features = state[:-2]  # Exclude Y and S
                dist = np.sum((np.array(sample_state) - np.array(state_features))**2)
                if dist < min_dist:
                    min_dist = dist
                    closest_idx = j
            
            # Apply transformation with some noise for continuous output
            if hasattr(self, 'transformation_probs_'):
                # Sample from transformation distribution
                probs = self.transformation_probs_[closest_idx]
                if np.sum(probs) > 0:
                    target_idx = np.random.choice(len(probs), p=probs/np.sum(probs))
                    target_state = self.states_[target_idx]
                    
                    # Map back to continuous space with small perturbation
                    for feat_idx in range(X.shape[1]):
                        bin_val = target_state[feat_idx]
                        if bin_val < len(self.feature_bins_[feat_idx]) - 1:
                            # Add small random perturbation within bin
                            bin_start = self.feature_bins_[feat_idx][bin_val]
                            bin_end = self.feature_bins_[feat_idx][bin_val + 1]
                            X_transformed[i, feat_idx] = np.random.uniform(bin_start, bin_end)
        
        return X_transformed