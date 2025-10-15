# Relaxed Equalized Odds Implementation

This document describes the implementation of relaxed equalized odds constraints in Fairlearn's ThresholdOptimizer.

## Overview

The relaxed equalized odds feature allows users to specify a tolerance parameter (`tol`) when using the `equalized_odds` constraint. This enables a controlled trade-off between fairness and performance by allowing small violations of the strict equalized odds constraint.

## Key Changes

### 1. Removed Restriction
- Removed the `ValueError` that previously prevented using the `tol` parameter with `equalized_odds`
- Updated documentation to reflect that relaxed constraints now support equalized odds

### 2. New Algorithm Implementation
- Added `_threshold_optimization_for_relaxed_equalized_odds()` method
- Implements a comprehensive search over ROC curve combinations for different groups
- Finds the optimal solution that maximizes the objective while keeping TPR and FPR differences within tolerance

### 3. Constraint Handling
- For equalized odds with tolerance `tol`, the algorithm ensures:
  - `max(TPR_differences) <= tol`
  - `max(FPR_differences) <= tol`
- The constraint is satisfied when `max(tpr_range, fpr_range) <= tol`

## Algorithm Details

The relaxed equalized odds algorithm works as follows:

1. **ROC Curve Construction**: Build ROC curves for each sensitive group
2. **Combination Search**: Search over combinations of points on different group ROC curves
3. **Constraint Checking**: For each combination, verify that TPR and FPR ranges are within tolerance
4. **Objective Optimization**: Among feasible solutions, select the one with maximum objective value
5. **Fallback**: If no relaxed solution exists, fall back to strict equalized odds

## Usage Example

```python
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.linear_model import LogisticRegression

# Train base classifier
classifier = LogisticRegression()
classifier.fit(X_train, y_train)

# Apply relaxed equalized odds
postprocessor = ThresholdOptimizer(
    estimator=classifier,
    constraints="equalized_odds",
    objective="accuracy_score",
    tol=0.1,  # Allow up to 0.1 difference in TPR/FPR between groups
    prefit=True
)

postprocessor.fit(X_train, y_train, sensitive_features=sensitive_features_train)
predictions = postprocessor.predict(X_test, sensitive_features=sensitive_features_test)
```

## Benefits

1. **Flexibility**: Allows users to control the fairness-performance trade-off
2. **Practical**: Enables solutions when strict equalized odds is too restrictive
3. **Backward Compatible**: Existing code continues to work unchanged
4. **Interpretable**: The tolerance parameter has clear meaning (maximum allowed difference)

## Implementation Notes

- The algorithm uses a grid search approach for efficiency
- Search space is limited to prevent excessive computation time
- Constraint violations are tracked for debugging and validation
- The implementation maintains compatibility with existing ThresholdOptimizer features

## Testing

The implementation includes comprehensive tests that verify:
- Basic functionality works correctly
- Constraint violations stay within specified tolerance
- Objective values are non-decreasing compared to strict constraints
- Integration with existing test suite

## Future Enhancements

Potential improvements for future versions:
1. More sophisticated optimization algorithms (e.g., linear programming)
2. Support for additional constraint types with tolerance
3. Multi-objective optimization capabilities
4. Performance optimizations for large datasets