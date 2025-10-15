.. _mitigation:

Mitigation Algorithms
=====================

Fairlearn provides several algorithms for mitigating fairness issues in machine learning models. These algorithms can be applied at different stages of the machine learning pipeline.

Preprocessing
-------------

Preprocessing algorithms transform the training data to remove bias before model training.

.. _calmon_preprocessing:

Calmon Preprocessing
~~~~~~~~~~~~~~~~~~~~

The :class:`fairlearn.preprocessing.CalmonPreprocessing` class implements the optimization-based pre-processing method from Calmon et al. [1]_. This method learns a probabilistic transformation of the data that achieves demographic parity while limiting individual distortions.

.. code-block:: python

    from fairlearn.preprocessing import CalmonPreprocessing
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    
    # Assume X contains sensitive features
    preprocessor = CalmonPreprocessing(sensitive_feature_ids=[4, 5])
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression())
    ])
    
    model.fit(X, y)

Key parameters:
- ``sensitive_feature_ids``: Indices or names of sensitive features
- ``epsilon``: Maximum allowed individual distortion
- ``lambda_``: Regularization parameter for distortion

.. _lfr_preprocessing:

Learning Fair Representations (LFR)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :class:`fairlearn.preprocessing.LFR` class implements the Learning Fair Representations method from Zemel et al. [2]_. This method learns a latent representation that preserves information about the data while removing information about sensitive attributes.

.. code-block:: python

    from fairlearn.preprocessing import LFR
    
    preprocessor = LFR(n_features=10, Ax=0.01, Ay=1.0, Az=50.0)
    preprocessor.fit(X, y, sensitive_features=sensitive_features)
    Z = preprocessor.transform(X)

Key parameters:
- ``n_features``: Dimension of the latent representation
- ``Ax``, ``Ay``, ``Az``: Weights for reconstruction, prediction, and fairness losses

Postprocessing
--------------

Postprocessing algorithms adjust model predictions after they are made.

.. _relaxed_threshold_optimizer:

Relaxed Threshold Optimizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :class:`fairlearn.postprocessing.RelaxedThresholdOptimizer` class extends the standard threshold optimizer by allowing relaxed fairness constraints. This enables exploring the trade-off between accuracy and fairness.

.. code-block:: python

    from fairlearn.postprocessing import RelaxedThresholdOptimizer
    from sklearn.linear_model import LogisticRegression
    
    estimator = LogisticRegression()
    postprocessor = RelaxedThresholdOptimizer(
        estimator=estimator,
        constraints="equalized_odds",
        tolerance=0.1  # Allow 10% difference in TPR/FPR
    )
    
    postprocessor.fit(X, y, sensitive_features=sensitive_features)
    y_pred = postprocessor.predict(X_test, sensitive_features=s_test)

Key parameters:
- ``tolerance``: Maximum allowed difference in metrics between groups
- ``constraints``: Fairness constraints (currently supports "equalized_odds")

References
----------

.. [1] Calmon, F., Wei, D., Vinzamuri, B., Ramamurthy, K. N., & Varshney, K. R. (2017). 
       Optimized pre-processing for discrimination prevention. Advances in neural information processing systems, 30.
.. [2] Zemel, R., Wu, Y., Swersky, K., Pitassi, T., & Dwork, C. (2013). 
       Learning fair representations. In International conference on machine learning (pp. 325-333). PMLR.