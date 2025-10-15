#!/usr/bin/env python3
"""
Example demonstrating relaxed equalized odds functionality in Fairlearn.

This example shows how to use the tolerance parameter with equalized_odds constraint
to achieve a trade-off between fairness and performance.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.metrics import equalized_odds_difference

def create_biased_dataset(n_samples=1000, random_state=42):
    """Create a dataset with inherent bias between groups."""
    np.random.seed(random_state)
    
    # Generate features
    X = np.random.randn(n_samples, 3)
    
    # Create sensitive attribute
    sensitive_features = np.random.choice(['Group_A', 'Group_B'], size=n_samples)
    
    # Create biased labels - Group A has advantage
    y = np.zeros(n_samples)
    for i in range(n_samples):
        if sensitive_features[i] == 'Group_A':
            # Easier threshold for Group A
            y[i] = (X[i, 0] + X[i, 1] + X[i, 2] + 0.5 > 0).astype(int)
        else:
            # Harder threshold for Group B  
            y[i] = (X[i, 0] + X[i, 1] + X[i, 2] - 0.5 > 0).astype(int)
    
    return X, y, sensitive_features

def main():
    print("Relaxed Equalized Odds Example")
    print("=" * 40)
    
    # Create biased dataset
    X, y, sensitive_features = create_biased_dataset()
    
    # Split data
    X_train, X_test, y_train, y_test, sf_train, sf_test = train_test_split(
        X, y, sensitive_features, test_size=0.3, random_state=42, stratify=y
    )
    
    # Train base classifier
    base_classifier = LogisticRegression(random_state=42)
    base_classifier.fit(X_train, y_train)
    
    print(f"Dataset size: {len(y_train)} training, {len(y_test)} test")
    print(f"Groups: {np.unique(sensitive_features)}")
    
    # Test different approaches
    approaches = [
        ("Unmitigated", None, None),
        ("Strict Equalized Odds", "equalized_odds", None),
        ("Relaxed EO (tol=0.05)", "equalized_odds", 0.05),
        ("Relaxed EO (tol=0.10)", "equalized_odds", 0.10),
        ("Relaxed EO (tol=0.20)", "equalized_odds", 0.20),
    ]
    
    print("\nResults:")
    print("-" * 80)
    print(f"{'Approach':<25} {'Accuracy':<10} {'EO Difference':<15} {'Objective':<10}")
    print("-" * 80)
    
    for name, constraint, tolerance in approaches:
        if constraint is None:
            # Unmitigated baseline
            predictions = base_classifier.predict(X_test)
            accuracy = np.mean(predictions == y_test)
            eo_diff = equalized_odds_difference(y_test, predictions, sensitive_features=sf_test)
            objective = accuracy
        else:
            # Apply postprocessing
            postprocessor = ThresholdOptimizer(
                estimator=base_classifier,
                constraints=constraint,
                objective="accuracy_score",
                prefit=True,
                tol=tolerance,
                grid_size=100
            )
            
            postprocessor.fit(X_train, y_train, sensitive_features=sf_train)
            predictions = postprocessor.predict(X_test, sensitive_features=sf_test)
            
            accuracy = np.mean(predictions == y_test)
            eo_diff = equalized_odds_difference(y_test, predictions, sensitive_features=sf_test)
            objective = postprocessor._y_best
        
        print(f"{name:<25} {accuracy:<10.4f} {eo_diff:<15.4f} {objective:<10.4f}")
    
    print("-" * 80)
    print("\nKey Observations:")
    print("- Strict equalized odds achieves perfect fairness (EO diff ≈ 0) but may reduce accuracy")
    print("- Relaxed equalized odds allows controlled trade-off between fairness and performance")
    print("- Higher tolerance values allow better performance at the cost of some fairness")
    print("- The tolerance parameter controls the maximum allowed difference in TPR/FPR between groups")

if __name__ == "__main__":
    main()