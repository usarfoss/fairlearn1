# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import numpy as np

from fairlearn.preprocessing import LearningFairRepresentations


def test_lfr_shapes_and_types():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    lfr = LearningFairRepresentations(n_prototypes=3, max_iter=5, random_state=0)
    lfr.fit(X, y=None, sensitive_features=np.array([0, 0, 1, 1]))
    Z = lfr.transform(X)
    assert Z.shape == (4, 3)
    assert np.allclose(Z.sum(axis=1), 1.0)


