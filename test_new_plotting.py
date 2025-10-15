#!/usr/bin/env python3

"""Simple test script for the new plotting function."""

import numpy as np
from sklearn.metrics import accuracy_score, recall_score
from fairlearn.metrics import MetricFrame
from fairlearn.experimental.enable_metric_frame_plotting import plot_metric_frame_with_ci

# Create sample data
np.random.seed(42)
n_samples = 100
y_true = np.random.randint(0, 2, n_samples)
y_pred = np.random.randint(0, 2, n_samples)
sensitive_features = np.random.choice(['A', 'B'], n_samples)

# Create MetricFrame with confidence intervals
metrics = {
    'accuracy': accuracy_score,
    'recall': recall_score
}

mf = MetricFrame(
    metrics=metrics,
    y_true=y_true,
    y_pred=y_pred,
    sensitive_features=sensitive_features,
    n_boot=100,  # Enable bootstrapping
    ci_quantiles=[0.025, 0.975],  # 95% confidence interval
    random_state=42
)

print("MetricFrame created successfully with CI")
print("Available metrics:", list(mf.by_group.columns))
print("CI quantiles:", mf.ci_quantiles)
print("By group data:")
print(mf.by_group)

# Test the new plotting function
try:
    import matplotlib.pyplot as plt
    
    # Test basic plotting
    axs = plot_metric_frame_with_ci(mf, kind='bar')
    plt.title("Test Plot with Confidence Intervals")
    plt.tight_layout()
    plt.savefig('test_plot.png')
    plt.close()
    
    print("✓ Plotting function works successfully!")
    print("✓ Plot saved as 'test_plot.png'")
    
except ImportError:
    print("⚠ Matplotlib not available, skipping plot generation")
except Exception as e:
    print(f"✗ Error in plotting: {e}")

print("Test completed!")