# Conditional Demographic Disparity (CDD) Implementation Summary

## Overview
This implementation adds the Conditional Demographic Disparity (CDD) metric to fairlearn.metrics as requested in issue #6. The CDD metric is based on the paper "Why Fairness Cannot Be Automated: Bridging the Gap Between EU Non-Discrimination Law and AI" by Sandra Wachter, Brent Mittelstadt, Chris Russell (https://arxiv.org/abs/2005.05906).

## What was implemented

### 1. Core Implementation (`fairlearn/metrics/_conditional_demographic_disparity.py`)
- `conditional_demographic_disparity()`: Basic CDD function for API consistency
- `make_conditional_demographic_disparity_metric()`: Helper function that creates CDD metrics with access to overall dataset statistics
- `_make_cdd_metric_with_overall_data()`: Internal helper that handles the complex CDD calculation logic

### 2. Integration with fairlearn.metrics
- Added imports to `fairlearn/metrics/__init__.py`
- Added imports to `fairlearn/metrics/_fairness_metrics.py`
- Functions are now available as `from fairlearn.metrics import conditional_demographic_disparity, make_conditional_demographic_disparity_metric`

### 3. Comprehensive Testing (`test/unit/metrics/test_conditional_demographic_disparity.py`)
- Tests for basic CDD calculation
- Tests for edge cases (zero/one selection rates)
- Tests for sample weights support
- Tests for MetricFrame integration
- Tests for different pos_label values
- Tests for helper function functionality

### 4. Documentation
- Added CDD section to `docs/user_guide/assessment/common_fairness_metrics.rst`
- Mathematical definition and interpretation
- Usage examples with MetricFrame
- Added to fairness metrics summary table
- Added Wachter et al. paper reference to `docs/refs.bib`

### 5. Example (`examples/plot_conditional_demographic_disparity.py`)
- Demonstrates CDD usage with synthetic data
- Shows interpretation of results
- Includes manual verification of calculations

## Key Features

### Mathematical Definition
```
CDD = (P(Ŷ=1|A=a) - P(Ŷ=1)) / (P(Ŷ=1) * (1 - P(Ŷ=1)))
```

Where:
- P(Ŷ=1|A=a) is the selection rate for group a
- P(Ŷ=1) is the overall selection rate
- The denominator is the variance of the overall selection rate

### Value Interpretation
- **0**: No disparity (ideal)
- **Positive values**: Group has higher selection rate than overall
- **Negative values**: Group has lower selection rate than overall  
- **Values close to ±1**: High disparity

### Integration with MetricFrame
The implementation works seamlessly with MetricFrame:

```python
from fairlearn.metrics import MetricFrame, make_conditional_demographic_disparity_metric

# Create CDD metric
cdd_metric = make_conditional_demographic_disparity_metric(y_pred)

# Use with MetricFrame
mf = MetricFrame(
    metrics={'cdd': cdd_metric},
    y_true=y_true,
    y_pred=y_pred,
    sensitive_features=sensitive_features
)

# Access results
print(mf.by_group['cdd'])  # CDD for each group
print(mf.overall['cdd'])   # Overall CDD (always 0)
```

## Technical Challenges Addressed

### 1. Access to Overall Statistics
The main challenge was that MetricFrame splits data by groups before passing to metric functions, but CDD needs overall dataset statistics. This was solved by:
- Creating a helper function that pre-computes overall statistics
- Using functools.partial-like approach to bind overall data to the metric function
- Maintaining compatibility with MetricFrame's sample_params system

### 2. API Consistency
- The basic `conditional_demographic_disparity()` function maintains API consistency with other fairness metrics
- The `make_conditional_demographic_disparity_metric()` helper provides the specialized functionality needed for proper CDD calculation

### 3. Edge Cases
- Handles division by zero when overall selection rate is 0 or 1
- Supports sample weights throughout the calculation
- Works with different pos_label values

## Commits Made

1. **FEAT: Add conditional demographic disparity (CDD) metric** (635cf2e)
   - Core implementation of CDD functions
   - Comprehensive test suite
   - Example script

2. **DOCS: Add CDD metric to user guide and bibliography** (af2700b)
   - Added CDD documentation to user guide
   - Added paper reference to bibliography
   - Updated fairness metrics summary

3. **IMPROVE: Clarify CDD function usage and documentation** (e4a5af0)
   - Simplified basic function for clarity
   - Improved documentation and cross-references
   - Better guidance on proper usage patterns

## Usage Examples

### Basic Usage
```python
from fairlearn.metrics import make_conditional_demographic_disparity_metric, MetricFrame

# Create metric
cdd_metric = make_conditional_demographic_disparity_metric(y_pred)

# Use with MetricFrame
mf = MetricFrame(
    metrics={'cdd': cdd_metric},
    y_true=y_true,
    y_pred=y_pred,
    sensitive_features=sensitive_features
)
```

### With Sample Weights
```python
cdd_metric = make_conditional_demographic_disparity_metric(y_pred, sample_weight=sample_weight)
mf = MetricFrame(
    metrics={'cdd': cdd_metric},
    y_true=y_true,
    y_pred=y_pred,
    sensitive_features=sensitive_features,
    sample_params={'cdd': {'sample_weight': sample_weight}}
)
```

### Aggregation Functions
```python
# Use standard MetricFrame aggregation
print(mf.group_max()['cdd'])    # Maximum CDD across groups
print(mf.difference()['cdd'])   # Difference between max and min CDD
```

## Testing
All functionality has been thoroughly tested:
- ✅ Basic CDD calculation
- ✅ MetricFrame integration  
- ✅ Sample weights support
- ✅ Edge cases handling
- ✅ Different pos_label values
- ✅ Aggregation functions
- ✅ API consistency

The implementation successfully resolves issue #6 by providing a complete, well-documented, and tested implementation of the Conditional Demographic Disparity metric for the fairlearn library.