"""
Learning Fair Representations for Demographic Parity
====================================================

This example demonstrates the Learning Fair Representations (LFR) algorithm
introduced by Zemel et al. (2013). The algorithm learns a latent representation
that encodes the data well but obfuscates information about sensitive attributes.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from fairlearn.preprocessing import LearningFairRepresentations
from fairlearn.metrics import demographic_parity_difference

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Matplotlib not available, skipping visualizations")

# %%
# Generate synthetic dataset
# --------------------------
# We create a synthetic dataset where the sensitive attribute is correlated
# with some features, creating potential for unfair predictions.

np.random.seed(42)
X, y = make_classification(
    n_samples=1000, 
    n_features=10, 
    n_informative=5, 
    n_redundant=2, 
    n_classes=2,
    random_state=42
)

# Create sensitive attribute correlated with first feature
sensitive_features = (X[:, 0] > np.median(X[:, 0])).astype(int)

# Split the data
X_train, X_test, y_train, y_test, sf_train, sf_test = train_test_split(
    X, y, sensitive_features, test_size=0.3, random_state=42
)

print(f"Dataset shape: {X.shape}")
print(f"Sensitive feature distribution: {np.bincount(sensitive_features)}")

# %%
# Train models with and without LFR
# ----------------------------------

# Original model (without fairness preprocessing)
model_original = LogisticRegression(random_state=42, max_iter=1000)
model_original.fit(X_train, y_train)
y_pred_original = model_original.predict(X_test)

# LFR preprocessing + model
lfr = LearningFairRepresentations(k=5, max_iter=100, random_state=42)
lfr.fit(X_train, y_train, sensitive_features=sf_train)

X_train_fair = lfr.transform(X_train)
X_test_fair = lfr.transform(X_test)

model_fair = LogisticRegression(random_state=42, max_iter=1000)
model_fair.fit(X_train_fair, y_train)
y_pred_fair = model_fair.predict(X_test_fair)

# Alternative: Use LFR as end-to-end classifier
y_pred_lfr_direct = lfr.predict(X_test)

# %%
# Evaluate fairness and accuracy
# ------------------------------

# Calculate metrics
accuracy_original = accuracy_score(y_test, y_pred_original)
accuracy_fair = accuracy_score(y_test, y_pred_fair)
accuracy_lfr_direct = accuracy_score(y_test, y_pred_lfr_direct)

dp_original = demographic_parity_difference(y_test, y_pred_original, sensitive_features=sf_test)
dp_fair = demographic_parity_difference(y_test, y_pred_fair, sensitive_features=sf_test)
dp_lfr_direct = demographic_parity_difference(y_test, y_pred_lfr_direct, sensitive_features=sf_test)

print("\nResults:")
print("=" * 50)
print(f"{'Method':<25} {'Accuracy':<10} {'DP Difference':<15}")
print("-" * 50)
print(f"{'Original':<25} {accuracy_original:<10.3f} {abs(dp_original):<15.3f}")
print(f"{'LFR + LogReg':<25} {accuracy_fair:<10.3f} {abs(dp_fair):<15.3f}")
print(f"{'LFR Direct':<25} {accuracy_lfr_direct:<10.3f} {abs(dp_lfr_direct):<15.3f}")

# %%
# Visualize the transformation
# ----------------------------

if HAS_MATPLOTLIB:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original feature space (first two features)
    scatter1 = axes[0].scatter(X_test[:, 0], X_test[:, 1], c=sf_test, cmap='RdYlBu', alpha=0.7)
    axes[0].set_title('Original Feature Space')
    axes[0].set_xlabel('Feature 1')
    axes[0].set_ylabel('Feature 2')
    plt.colorbar(scatter1, ax=axes[0], label='Sensitive Attribute')
    
    # Transformed feature space (first two prototypes)
    scatter2 = axes[1].scatter(X_test_fair[:, 0], X_test_fair[:, 1], c=sf_test, cmap='RdYlBu', alpha=0.7)
    axes[1].set_title('LFR Transformed Space')
    axes[1].set_xlabel('Prototype 1 Probability')
    axes[1].set_ylabel('Prototype 2 Probability')
    plt.colorbar(scatter2, ax=axes[1], label='Sensitive Attribute')
    
    plt.tight_layout()
    plt.show()
else:
    print("\nVisualization skipped (matplotlib not available)")
    print(f"Original feature range: [{X_test[:, 0].min():.2f}, {X_test[:, 0].max():.2f}]")
    print(f"Transformed feature range: [{X_test_fair[:, 0].min():.2f}, {X_test_fair[:, 0].max():.2f}]")

# %%
# Analyze prototype distributions
# -------------------------------

print(f"\nTransformation Analysis:")
print(f"Original features: {X_train.shape[1]}")
print(f"Learned prototypes: {lfr.k}")
print(f"Transformed features: {X_train_fair.shape[1]}")

# Show prototype weights if available
if lfr.w_ is not None:
    print(f"Prototype weights for prediction: {lfr.w_}")

# Show fairness improvement
fairness_improvement = abs(dp_original) - abs(dp_fair)
print(f"\nFairness improvement (DP reduction): {fairness_improvement:.3f}")
if fairness_improvement > 0:
    print("✓ LFR successfully reduced demographic parity difference")
else:
    print("⚠ LFR did not improve fairness on this dataset")