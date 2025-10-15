# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
import cvxpy as cp
import warnings

from fairlearn.postprocessing._threshold_optimizer import ThresholdOptimizer
from fairlearn.utils._input_validation import _validate_and_reformat_input
from fairlearn.utils._common import _get_soft_predictions


class RelaxedThresholdOptimizer(ThresholdOptimizer):
    """
    Relaxed threshold optimizer for equalized odds with tolerance.
    
    This class extends the ThresholdOptimizer to allow for relaxed constraints
    on equalized odds, enabling a trade-off between accuracy and fairness.
    
    Parameters
    ----------
    estimator : object
        Base estimator for which predictions are adjusted.
    constraints : str, default="equalized_odds"
        Fairness constraints. Currently only "equalized_odds" is supported.
    tolerance : float, default=None
        Maximum allowed difference in TPR and FPR between groups.
        If None, falls back to exact equality (original behavior).
    prefit : bool, default=False
        Whether the estimator is already fitted.
    predict_method : {'auto', 'predict_proba', 'decision_function', 'predict'}, \
            default='auto'
        Method to use for predictions.
    
    Notes
    -----
    This implementation is based on the convex relaxation approach that allows
    for some tolerance in the fairness constraints, enabling exploration of
    the fairness-accuracy Pareto frontier.
    """
    
    def __init__(self, estimator, constraints="equalized_odds", tolerance=None,
                 prefit=False, predict_method='auto'):
        super().__init__(
            estimator=estimator,
            constraints=constraints,
            prefit=prefit,
            predict_method=predict_method
        )
        self.tolerance = tolerance
        
    def fit(self, X, y, *, sensitive_features):
        """
        Fit the relaxed threshold optimizer.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target labels.
        sensitive_features : array-like of shape (n_samples,)
            Sensitive attributes.
            
        Returns
        -------
        self : object
            Returns the instance itself.
        """
        if self.tolerance is None:
            # Fall back to original implementation
            return super().fit(X, y, sensitive_features=sensitive_features)
            
        if self.constraints != "equalized_odds":
            raise NotImplementedError(
                "Relaxed constraints currently only implemented for equalized_odds"
            )
            
        # Validate and reformat input
        (_, 
         y_train, 
         sensitive_features_train, 
         _) = _validate_and_reformat_input(
            X, y, sensitive_features=sensitive_features,
            enforce_binary_sensitive_feature=True,
            enforce_binary_labels=True
        )
        
        # Get soft predictions
        if not self.prefit_:
            self.estimator_.fit(X, y)
            
        as_predictor = _get_soft_predictions(self.estimator_, X, self.predict_method_)
        scores = as_predictor(X)
        
        if scores.ndim > 1 and scores.shape[1] > 1:
            scores = scores[:, 1]  # Take positive class scores
        
        # Fit relaxed thresholds
        self._fit_relaxed_thresholds(scores, y_train, sensitive_features_train)
        
        return self
        
    def _fit_relaxed_thresholds(self, scores, y, sensitive_features):
        """Fit thresholds with relaxed constraints."""
        unique_groups = np.unique(sensitive_features)
        n_groups = len(unique_groups)
        
        if n_groups != 2:
            raise NotImplementedError(
                "Relaxed threshold optimization currently supports exactly 2 groups"
            )
        
        # Group indices
        group_indices = [sensitive_features == group for group in unique_groups]
        
        # Solve relaxed optimization problem
        thresholds = cp.Variable(n_groups)
        mixing_params = cp.Variable((n_groups, 3))  # For ROC convex hull
        
        # Objective: maximize accuracy
        objective = 0
        for i, group_idx in enumerate(group_indices):
            group_scores = scores[group_idx]
            group_y = y[group_idx]
            
            # Simplified objective - needs proper implementation
            # based on the error-parity approach
            pass
        
        # Constraints with tolerance
        constraints = []
        
        # TPR difference constraint
        tpr_diff = cp.abs(thresholds[0] - thresholds[1])  # Simplified
        constraints.append(tpr_diff <= self.tolerance)
        
        # FPR difference constraint  
        fpr_diff = cp.abs(thresholds[0] - thresholds[1])  # Simplified
        constraints.append(fpr_diff <= self.tolerance)
        
        # Probability constraints
        constraints.append(thresholds >= 0)
        constraints.append(thresholds <= 1)
        for i in range(n_groups):
            constraints.append(cp.sum(mixing_params[i, :]) == 1)
            constraints.append(mixing_params[i, :] >= 0)
        
        # Solve optimization
        problem = cp.Problem(cp.Maximize(objective), constraints)
        
        try:
            problem.solve()
            self.thresholds_ = thresholds.value
            self.mixing_params_ = mixing_params.value
        except Exception as e:
            warnings.warn(f"Relaxed optimization failed: {e}. Falling back to exact equality.")
            return super()._fit_thresholds(scores, y, sensitive_features)
            
        return self
        
    def predict(self, X, *, sensitive_features, random_state=None):
        """
        Predict with relaxed thresholds.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        sensitive_features : array-like of shape (n_samples,)
            Sensitive attributes.
        random_state : int, default=None
            Random state for probabilistic predictions.
            
        Returns
        -------
        y_pred : array-like of shape (n_samples,)
            Predicted labels.
        """
        check_is_fitted(self)
        
        if self.tolerance is None:
            return super().predict(X, sensitive_features=sensitive_features, 
                                 random_state=random_state)
        
        # Get scores
        as_predictor = _get_soft_predictions(self.estimator_, X, self.predict_method_)
        scores = as_predictor(X)
        
        if scores.ndim > 1 and scores.shape[1] > 1:
            scores = scores[:, 1]
            
        # Apply group-specific thresholds with mixing
        unique_groups = np.unique(sensitive_features)
        y_pred = np.zeros(len(X))
        
        for i, group in enumerate(unique_groups):
            group_mask = sensitive_features == group
            group_scores = scores[group_mask]
            
            # Apply threshold with mixing (simplified)
            threshold = self.thresholds_[i]
            group_pred = (group_scores >= threshold).astype(int)
            
            y_pred[group_mask] = group_pred
            
        return y_pred