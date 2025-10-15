# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np

from fairlearn.preprocessing import Reweighing


def test_reweighing_weights_sum_reasonable():
    # simple synthetic data
    X = np.array([[0], [1], [2], [3]])
    y = np.array([0, 0, 1, 1])
    s = np.array(["A", "A", "B", "B"])  # balanced across y and s

    rw = Reweighing()
    rw.fit(X, y, sensitive_features=s)
    X_t, w = rw.transform(X)
    assert X_t is X
    # In a balanced case, weights should be equal
    assert np.allclose(w, w[0])


def test_reweighing_handles_imbalanced_groups():
    X = np.zeros((5, 1))
    y = np.array([0, 0, 0, 1, 1])
    s = np.array(["A", "A", "A", "B", "B"])  # imbalance in joint counts

    rw = Reweighing()
    rw.fit(X, y, sensitive_features=s)
    _, w = rw.transform(X)
    assert np.isfinite(w).all()


