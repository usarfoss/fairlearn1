"""
Conditional Demographic Disparity Example
==========================================

This example demonstrates the use of the Conditional Demographic Disparity (CDD) 
metric to assess fairness in binary classification.

The CDD metric measures how much a group's selection rate deviates from the 
overall selection rate, normalized by the variance of the overall selection rate.
"""

import numpy as np
from fairlearn.metrics import MetricFrame, make_conditional_demographic_disparity_metric

# Create sample data
np.random.seed(42)
n_samples = 1000

# Generate sensitive features (two groups: A and B)
sensitive_features = np.random.choice(['A', 'B'], size=n_samples, p=[0.6, 0.4])

# Generate true labels
y_true = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])

# Generate predictions with bias (group A has higher selection rate)
y_pred = np.zeros(n_samples)
for i in range(n_samples):
    if sensitive_features[i] == 'A':
        # Group A: higher probability of positive prediction
        y_pred[i] = np.random.choice([0, 1], p=[0.4, 0.6])
    else:
        # Group B: lower probability of positive prediction  
        y_pred[i] = np.random.choice([0, 1], p=[0.8, 0.2])

print("Conditional Demographic Disparity Example")
print("=" * 45)

# Calculate selection rates for each group
selection_rate_A = np.mean(y_pred[sensitive_features == 'A'])
selection_rate_B = np.mean(y_pred[sensitive_features == 'B'])
overall_selection_rate = np.mean(y_pred)

print(f"Selection rate for group A: {selection_rate_A:.3f}")
print(f"Selection rate for group B: {selection_rate_B:.3f}")
print(f"Overall selection rate: {overall_selection_rate:.3f}")
print()

# Create CDD metric
cdd_metric = make_conditional_demographic_disparity_metric(y_pred)

# Use with MetricFrame
mf = MetricFrame(
    metrics={'cdd': cdd_metric},
    y_true=y_true,
    y_pred=y_pred,
    sensitive_features=sensitive_features
)

print("Conditional Demographic Disparity Results:")
print(f"CDD for group A: {mf.by_group['cdd']['A']:.3f}")
print(f"CDD for group B: {mf.by_group['cdd']['B']:.3f}")
print(f"CDD overall: {mf.overall['cdd']:.3f}")
print()

print("Interpretation:")
print("- CDD = 0: No disparity (ideal)")
print("- CDD > 0: Group has higher selection rate than overall")
print("- CDD < 0: Group has lower selection rate than overall")
print("- Values close to ±1 indicate high disparity")
print()

# Calculate expected CDD values manually for verification
variance_term = overall_selection_rate * (1 - overall_selection_rate)
expected_cdd_A = (selection_rate_A - overall_selection_rate) / variance_term
expected_cdd_B = (selection_rate_B - overall_selection_rate) / variance_term

print("Manual verification:")
print(f"Expected CDD for group A: {expected_cdd_A:.3f}")
print(f"Expected CDD for group B: {expected_cdd_B:.3f}")