# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np

from fairlearn.metrics import generalized_entropy_index, atkinson_index


def test_gei_equal_distribution_zero():
    x = np.array([1, 1, 1, 1], dtype=float)
    assert generalized_entropy_index(x, alpha=0) == 0.0
    assert generalized_entropy_index(x, alpha=1) == 0.0
    assert generalized_entropy_index(x, alpha=2) == 0.0


def test_gei_simple_cases():
    x = np.array([0.0, 0.0, 2.0, 2.0])
    # Nonzero inequality
    v0 = generalized_entropy_index(x, alpha=0)
    v1 = generalized_entropy_index(x, alpha=1)
    v2 = generalized_entropy_index(x, alpha=2)
    assert v0 >= 0 and v1 >= 0 and v2 >= 0


def test_atkinson_equal_distribution_zero():
    x = np.array([3, 3, 3, 3], dtype=float)
    assert atkinson_index(x, epsilon=0.5) == 0.0


def test_atkinson_increasing_with_inequality():
    x_equal = np.array([1, 1, 1, 1], dtype=float)
    x_ineq = np.array([0, 0, 2, 2], dtype=float)
    a_equal = atkinson_index(x_equal, epsilon=0.5)
    a_ineq = atkinson_index(x_ineq, epsilon=0.5)
    assert a_ineq >= a_equal


