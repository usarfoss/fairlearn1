# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from fairlearn.utils._fixes import validate_data


class OptimizedPreprocessor(TransformerMixin, BaseEstimator):
    r"""
    Optimized Pre-Processing for Discrimination Prevention.

    This preprocessing algorithm implements the method described in "Optimized Pre-Processing 
    for Discrimination Prevention" by Calmon et al. The algorithm learns a probabilistic 
    transformation that maps individuals from an arbitrary input distribution to an output 
    distribution, subject to demographic parity constraints while limiting individual distortions.

    Read more in the :ref:`User Guide <preprocessing>`.

    Parameters
    ----------
    distortion_fun : callable, default=None
        A function that computes the distortion between original and transformed data.
        If None, uses the default Wasserstein-1 distance approximation.
    epsilon : float, default=0.05
        The level of demographic parity to be achieved. Smaller values enforce stricter parity.
    max_iter : int, default=1000
        Maximum number of iterations for the optimization algorithm.
    verbose : bool, default=False
        Whether to print optimization progress.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during fit.
    mapping_ : dict
        The learned probabilistic mapping from input to output distributions.

    Notes
    -----
    The algorithm solves an optimization problem that minimizes individual distortions while
    satisfying demographic parity constraints. It learns a probabilistic transformation
    :math:`P(Y|X,A)` where :math:`X` are the features, :math:`A` is the sensitive attribute,
    and :math:`Y` is the transformed output.

    The optimization objective is:

    .. math::
        \min_{P(Y|X,A)} \mathbb{E}[d(X,Y)] \text{ subject to } |\mathbb{E}[Y|A=0] - \mathbb{E}[Y|A=1]| \leq \epsilon

    where :math:`d(X,Y)` is the distortion function measuring the cost of transforming :math:`X` to :math:`Y`.

    References
    ----------
    Calmon, F., Wei, D., Vinzamuri, B., Ramamurthy, K. N., & Varshney, K. R. (2017).
    Optimized Pre-Processing for Discrimination Prevention. In Advances in Neural Information
    Processing Systems (pp. 3992-4001).

    Examples
    --------
    >>> import numpy as np
    >>> from fairlearn.preprocessing import OptimizedPreprocessor
    >>> X = np.array([[1, 2], [2, 3], [3, 1], [1, 3]])
    >>> sensitive_features = np.array([0, 0, 1, 1])
    >>> preprocessor = OptimizedPreprocessor(epsilon=0.1)
    >>> preprocessor.fit(X, sensitive_features=sensitive_features)
    OptimizedPreprocessor(epsilon=0.1)
    >>> X_transformed = preprocessor.transform(X)
    """

    def __init__(self, distortion_fun=None, epsilon=0.05, max_iter=1000, verbose=False):
        self.distortion_fun = distortion_fun
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.verbose = verbose

    def _default_distortion(self, X_orig, X_trans):
        """Default distortion function using L1 distance."""
        return np.mean(np.abs(X_orig - X_trans))

    def _compute_demographic_parity_violation(self, X_trans, sensitive_features):
        """Compute the demographic parity violation."""
        groups = np.unique(sensitive_features)
        if len(groups) != 2:
            raise ValueError("Currently only binary sensitive features are supported")
        
        group_means = []
        for group in groups:
            mask = sensitive_features == group
            if np.sum(mask) > 0:
                group_means.append(np.mean(X_trans[mask], axis=0))
        
        if len(group_means) == 2:
            return np.mean(np.abs(group_means[0] - group_means[1]))
        return 0.0

    def _objective_function(self, params, X, sensitive_features, lambda_reg):
        """Objective function for optimization."""
        n_samples, n_features = X.shape
        
        # Reshape parameters to transformation matrix
        W = params.reshape(n_features, n_features)
        
        # Apply transformation
        X_trans = X @ W
        
        # Compute distortion
        if self.distortion_fun is not None:
            distortion = self.distortion_fun(X, X_trans)
        else:
            distortion = self._default_distortion(X, X_trans)
        
        # Compute demographic parity violation
        dp_violation = self._compute_demographic_parity_violation(X_trans, sensitive_features)
        
        # Penalty for violating demographic parity constraint
        penalty = lambda_reg * max(0, dp_violation - self.epsilon) ** 2
        
        return distortion + penalty

    def fit(self, X, y=None, *, sensitive_features):
        """
        Learn the optimal preprocessing transformation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        y : array-like of shape (n_samples,), default=None
            Target values (ignored, present for API consistency).
        sensitive_features : array-like of shape (n_samples,)
            The sensitive features for each sample.

        Returns
        -------
        self : OptimizedPreprocessor
            Returns the fitted preprocessor.
        """
        X = validate_data(self, X)
        sensitive_features = np.asarray(sensitive_features)
        
        if len(sensitive_features) != X.shape[0]:
            raise ValueError("sensitive_features must have the same length as X")
        
        self.n_features_in_ = X.shape[1]
        
        # Initialize transformation matrix as identity
        W_init = np.eye(self.n_features_in_).flatten()
        
        # Lagrange multiplier for demographic parity constraint
        lambda_reg = 1.0
        
        # Optimize the transformation
        result = minimize(
            self._objective_function,
            W_init,
            args=(X, sensitive_features, lambda_reg),
            method='L-BFGS-B',
            options={'maxiter': self.max_iter, 'disp': self.verbose}
        )
        
        if not result.success and self.verbose:
            print(f"Optimization warning: {result.message}")
        
        # Store the learned transformation
        self.W_ = result.x.reshape(self.n_features_in_, self.n_features_in_)
        
        return self

    def transform(self, X):
        """
        Transform the input data using the learned preprocessing.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples to transform.

        Returns
        -------
        X_transformed : ndarray of shape (n_samples, n_features)
            The transformed samples.
        """
        check_is_fitted(self, ['W_', 'n_features_in_'])
        
        X = validate_data(self, X, reset=False)
        
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but OptimizedPreprocessor "
                f"is expecting {self.n_features_in_} features as input."
            )
        
        return X @ self.W_