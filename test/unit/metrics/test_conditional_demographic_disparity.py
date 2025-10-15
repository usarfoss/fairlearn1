# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np
import pytest

from fairlearn.metrics import (
    MetricFrame,
    conditional_demographic_disparity,
    make_conditional_demographic_disparity_metric,
)


class TestConditionalDemographicDisparity:
    def test_cdd_basic_calculation(self):
        """Test basic CDD calculation with simple data."""
        # Simple case: group has higher selection rate than overall
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([1, 1, 0, 0])  # Overall selection rate = 0.5
        
        # For this group, selection rate = 0.5, overall = 0.5, so CDD = 0
        result = conditional_demographic_disparity(
            y_true, y_pred, sensitive_features=None
        )
        assert result == 0.0

    def test_cdd_with_disparity(self):
        """Test CDD calculation with actual disparity."""
        # Create data where group has different selection rate
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_pred_overall = np.array([1, 1, 0, 0, 1, 0])  # Overall selection rate = 3/6 = 0.5
        y_pred_group = np.array([1, 1, 1])  # Group selection rate = 1.0
        
        # Calculate expected CDD: (1.0 - 0.5) / (0.5 * 0.5) = 0.5 / 0.25 = 2.0
        # But we need to use the helper function for proper calculation
        cdd_metric = make_conditional_demographic_disparity_metric(y_pred_overall)
        result = cdd_metric(y_true[:3], y_pred_group)
        
        expected = (1.0 - 0.5) / (0.5 * 0.5)
        assert abs(result - expected) < 1e-10

    def test_cdd_zero_selection_rate(self):
        """Test CDD when overall selection rate is 0."""
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0])
        
        result = conditional_demographic_disparity(
            y_true, y_pred, sensitive_features=None
        )
        assert result == 0.0

    def test_cdd_one_selection_rate(self):
        """Test CDD when overall selection rate is 1."""
        y_true = np.array([1, 1, 1, 1])
        y_pred = np.array([1, 1, 1, 1])
        
        result = conditional_demographic_disparity(
            y_true, y_pred, sensitive_features=None
        )
        assert result == 0.0

    def test_cdd_with_sample_weights(self):
        """Test CDD calculation with sample weights."""
        y_true = np.array([0, 1, 0, 1])
        y_pred_overall = np.array([1, 1, 0, 0])
        sample_weight = np.array([1, 2, 1, 2])
        
        cdd_metric = make_conditional_demographic_disparity_metric(
            y_pred_overall, sample_weight=sample_weight
        )
        
        # Test with subset
        y_pred_group = np.array([1, 1])
        sample_weight_group = np.array([1, 2])
        
        result = cdd_metric(y_true[:2], y_pred_group, sample_weight=sample_weight_group)
        
        # Should not raise an error and return a float
        assert isinstance(result, float)

    def test_cdd_with_metricframe(self):
        """Test CDD integration with MetricFrame."""
        y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 0, 1, 1, 1, 0])
        sensitive_features = np.array(['A', 'B', 'A', 'A', 'B', 'B', 'A', 'B'])
        
        # Create CDD metric
        cdd_metric = make_conditional_demographic_disparity_metric(y_pred)
        
        # Use with MetricFrame
        mf = MetricFrame(
            metrics={'cdd': cdd_metric},
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive_features
        )
        
        # Check that results are computed for each group
        assert 'A' in mf.by_group['cdd']
        assert 'B' in mf.by_group['cdd']
        
        # Check that results are floats
        assert isinstance(mf.by_group['cdd']['A'], float)
        assert isinstance(mf.by_group['cdd']['B'], float)

    def test_cdd_pos_label_parameter(self):
        """Test CDD with different pos_label values."""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        
        # Test with pos_label=1 (default)
        result1 = conditional_demographic_disparity(
            y_true, y_pred, sensitive_features=None, pos_label=1
        )
        
        # Test with pos_label=0
        result0 = conditional_demographic_disparity(
            y_true, y_pred, sensitive_features=None, pos_label=0
        )
        
        # Both should be 0 since group rate equals overall rate
        assert result1 == 0.0
        assert result0 == 0.0

    def test_make_cdd_metric_helper(self):
        """Test the helper function for creating CDD metrics."""
        y_pred = np.array([1, 0, 1, 0, 1])
        
        # Create metric
        cdd_metric = make_conditional_demographic_disparity_metric(y_pred)
        
        # Test that it's callable
        assert callable(cdd_metric)
        
        # Test that it works with sample data
        y_true_sample = np.array([0, 1])
        y_pred_sample = np.array([1, 0])
        
        result = cdd_metric(y_true_sample, y_pred_sample)
        assert isinstance(result, float)

    def test_cdd_edge_cases(self):
        """Test CDD with edge cases."""
        # Empty arrays should raise appropriate errors
        with pytest.raises((ValueError, IndexError)):
            conditional_demographic_disparity(
                np.array([]), np.array([]), sensitive_features=None
            )
        
        # Single element arrays
        result = conditional_demographic_disparity(
            np.array([1]), np.array([1]), sensitive_features=None
        )
        assert result == 0.0  # Single element, no variance