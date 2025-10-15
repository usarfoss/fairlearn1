.. _preprocessing:

Preprocessing
=============

.. currentmodule:: fairlearn.preprocessing

Preprocessing algorithms transform the dataset to mitigate possible unfairness
present in the data.
Preprocessing algorithms in Fairlearn follow the :class:`sklearn.base.TransformerMixin`
class, meaning that they can :code:`fit` to the dataset and :code:`transform` it
(or :code:`fit_transform` to fit and transform in one go).

.. _correlation_remover:

Correlation Remover
-------------------

Sensitive features can be correlated with non-sensitive features in the dataset.
By applying the :code:`CorrelationRemover`, these correlations are projected away
while details from the original data are retained as much as possible (as measured
by the least-squares error). The user can control the level of projection via the
:code:`alpha` parameter.

In mathematical terms, assume we have the original dataset :math:`\mathbf{X}`, which
contains a set of **sensitive features** denoted by :math:`\mathbf{S}` and a set of
**non-sensitive features** denoted by :math:`\mathbf{Z}`. The goal is to remove
correlations between the sensitive features and the non-sensitive features.

Let :math:`m_s` and :math:`m_{ns}` denote the number of sensitive and non-sensitive
features, respectively.
Let :math:`\bar{\mathbf{s}}` represent the mean of the sensitive features, *i.e.*,
:math:`\bar{\mathbf{s}} = [\bar{s}_1, \dots, \bar{s}_{m_s}]^\top`, where
:math:`\bar{s}_j` is the mean of the :math:`j\text{-th}` sensitive feature.

For each non-sensitive feature :math:`\mathbf{z}_j\in\mathbb{R}^n`, where :math:`j=1,\dotsc,m_{ns}`,
we compute an optimal weight vector :math:`\mathbf{w}_j^* \in \mathbb{R}^{m_s}` that minimizes the
following least squares objective:

.. math::

    \min _{\mathbf{w}} \| \mathbf{z}_j - (\mathbf{S}-\mathbf{1}_n\times\bar{\mathbf{s}}^\top) \mathbf{w} \|_2^2

where :math:`\mathbf{1}_n` is the all-one vector in :math:`\mathbb{R}^n`.

In other words, :math:`\mathbf{w}_j^*` is the solution to a linear regression problem where we
project :math:`\mathbf{z}_j` onto the centered sensitive features. The weight matrix
:math:`\mathbf{W}^* = (\mathbf{w}_1^*, \dots, \mathbf{w}_{m_{ns}}^*)` is thus obtained by solving
this regression for each non-sensitive feature.

Once we have the optimal weight matrix :math:`\mathbf{W}^*`, we compute the **residual
non-sensitive features** :math:`\mathbf{Z}^*` as follows:

.. math::

    \mathbf{Z}^* = \mathbf{Z} - (\mathbf{S}-\mathbf{1}_n\times\bar{\mathbf{s}}^\top) \mathbf{W}^*

The columns in :math:`\mathbf{S}` will be dropped from the dataset :math:`\mathbf{X}`, and
:math:`\mathbf{Z}^*` will replace the original non-sensitive features :math:`\mathbf{Z}`, but the
hyper parameter :math:`\alpha` does allow you to tweak the amount of filtering that gets applied:

.. math::
    \mathbf{X}_{\text{tfm}} = \alpha \mathbf{X}_{\text{filtered}} + (1-\alpha) \mathbf{X}_{\text{orig}}

Note that the lack of correlation does not imply anything about statistical dependence.
In particular, since correlation measures linear relationships, it might still be
possible that non-linear relationships exist in the data. Therefore, we expect this
to be most appropriate as a preprocessing step for (generalized) linear models.

In the example below, the `Diabetes 130-Hospitals <https://www.openml.org/d/43874>`_
is loaded and the correlation between the African American race and
the non-sensitive features is removed. This dataset contains more races,
but in example we will only focus on the African American race.
The :code:`CorrelationRemover` will drop the sensitive features from the dataset.

.. doctest:: mitigation_preprocessing
    :options:  +NORMALIZE_WHITESPACE

    >>> from fairlearn.preprocessing import CorrelationRemover
    >>> import pandas as pd
    >>> from fairlearn.datasets import fetch_diabetes_hospital
    >>> data = fetch_diabetes_hospital()
    >>> X = data.data[["race", "time_in_hospital", "had_inpatient_days", "medicare"]]
    >>> X = pd.get_dummies(X)
    >>> X = X.drop(["race_Asian",
    ...                     "race_Caucasian",
    ...                     "race_Hispanic",
    ...                     "race_Other",
    ...                     "race_Unknown",
    ...                     "had_inpatient_days_False",
    ...                     "medicare_False"], axis=1)
    >>> cr = CorrelationRemover(sensitive_feature_ids=['race_AfricanAmerican'])
    >>> cr.fit(X)
    CorrelationRemover(sensitive_feature_ids=['race_AfricanAmerican'])
    >>> X_transform = cr.transform(X)

In the visualization below, we see the correlation values in the
original dataset. We are particularly interested in the correlations
between the 'race_AfricanAmerican' column and the three non-sensitive features
'time_in_hospital', 'had_inpatient_days' and 'medicare_True'. The target
variable is also included in these visualization for completeness, and it is
defined as a binary feature which indicated whether the readmission of a patient
occurred within 30 days of the release. We see that 'race_AfricanAmerican' is
not highly correlated with the three mentioned features, but we want to remove
these correlations nonetheless. The code for generating the correlation matrix
can be found in
`this example notebook
<../../auto_examples/plot_correlationremover_before_after.html>`_.

.. figure:: ../../auto_examples/images/sphx_glr_plot_correlationremover_before_after_001.png
    :align: center
    :target: ../../auto_examples/plot_correlationremover_before_after.html

In order to see the effect of :class:`CorrelationRemover`, we visualize
how the correlation matrix has changed after the transformation of the
dataset. Due to rounding, some of the 0.0 values appear as -0.0. Either
way, the :code:`CorrelationRemover` successfully removed all correlation
between 'race_AfricanAmerican' and the other columns while retaining
the correlation between the other features.

.. figure:: ../../auto_examples/images/sphx_glr_plot_correlationremover_before_after_002.png
    :align: center
    :target: ../../auto_examples/plot_correlationremover_before_after.html

We can also use the :code:`alpha` parameter with for instance :math:`\alpha=0.5`
to control the level of filtering between the sensitive and non-sensitive features.

.. doctest:: mitigation_preprocessing

    >>> cr = CorrelationRemover(sensitive_feature_ids=['race_AfricanAmerican'], alpha=0.5)
    >>> cr.fit(X)
    CorrelationRemover(alpha=0.5, sensitive_feature_ids=['race_AfricanAmerican'])
    >>> X_transform = cr.transform(X)

As we can see in the visualization below, not all correlation between
'race_AfricanAmerican' and the other columns was removed. This is exactly what
we would expect with :math:`\alpha=0.5`.

.. figure:: ../../auto_examples/images/sphx_glr_plot_correlationremover_before_after_003.png
    :align: center
    :target: ../../auto_examples/plot_correlationremover_before_after.html


.. _prototype_representation_learner:

Prototype Representation Learner
--------------------------------

:class:`~fairlearn.preprocessing.PrototypeRepresentationLearner` is a preprocessing algorithm and
a classifier that aims to learn a latent representation of the data that minimizes reconstruction
error, while simultaneously obfuscating information about sensitive features. It was introduced in
Zemel et al. (2013) :footcite:`pmlr-v28-zemel13`.

The latent representation consists of :math:`K` prototype vectors
:math:`\mathbf{v}_1, \dots, \mathbf{v}_K \in \mathbb{R}^d`, where :math:`d` is the dimension
of the input data, and a stochastic transformation matrix :math:`\mathbf{M} \in \mathbb{R}^{n \times k}`
that maps the input data :math:`\mathbf{X} \in \mathbb{R}^{n \times d}` to the prototypes.
Each entry :math:`M_{nk}` is the softmax of the distances of the sample :math:`n` to the prototype
vectors:

.. math::

    M_{nk} = \frac{\exp(-d(\mathbf{x}_n, \mathbf{v}_k))}{\sum_{k'=1}^{K} \exp(-d(\mathbf{x}_n, \mathbf{v}_{k'}))}

The algorithm works by solving an optimization problem that balances the trade-off between
classification accuracy, group and individual fairness, and reconstruction error. The objective
function is thus defined as a weighted sum of three terms:

.. math::

    \text{reconstruct_weight} \times L_x + \text{target_weight} \times L_y + \text{fairness_weight} \times L_z

where:

:math:`L_x` is the reconstruction error term that writes as:

.. math::

    L_x = \frac{1}{N} \sum_{n=1}^{N} \| \mathbf{x}_n - \hat{\mathbf{x}}_n \|_2^2

:math:`L_y` is the classification error term that is equal to the log loss:

.. math::

    L_y = -\frac{1}{N} \sum_{n=1}^{N} y_n \log(\hat{y}_n) + (1-y_n) \log(1-\hat{y}_n)

:math:`L_z` is the demographic parity difference's approximation term that is defined as:

.. math::

    L_z = \frac{1}{K \times \binom{G}{2}} \sum_{k=1}^{K} \sum_{g < g'} \left| M_{gk} - M_{g'k} \right|

where :math:`1\leq g, g'\leq G` are the indices of the groups in the sensitive features and
:math:`M_{gk}` is the average of the entries of the transformation matrix :math:`\mathbf{M}`
for group :math:`g` and prototype :math:`k`.




In the example below, we use the `Adult Income <https://archive.ics.uci.edu/ml/datasets/adult>`_
dataset to demonstrate the :code:`PrototypeRepresentationLearner`. This dataset contains sensitive
features such as race and sex. The goal is to transform the dataset so that the sensitive
features have less influence on the predictions of a downstream model.

.. doctest:: mitigation_preprocessing
    :options:  +NORMALIZE_WHITESPACE

    >>> from fairlearn.preprocessing import PrototypeRepresentationLearner
    >>> from fairlearn.datasets import fetch_adult
    >>> from sklearn.model_selection import train_test_split
    >>> from sklearn.preprocessing import StandardScaler
    >>> import pandas as pd
    >>> features_to_keep = ["fnlwgt", "capital-gain", "capital-loss", "hours-per-week", "age"]
    >>> sensitive_feature_id = "race_White"
    >>> raw_data = fetch_adult().frame
    >>> data, target = (
    ...     raw_data[features_to_keep + ["race"]],
    ...     raw_data["class"] == ">50K",
    ... )
    >>> data = pd.get_dummies(data)
    >>> data, sensitive_features = data[features_to_keep], data[sensitive_feature_id]
    >>> X_train, X_test, y_train, y_test, sf_train, sf_test = train_test_split(
    ...     data, target, sensitive_features, test_size=0.3, random_state=42
    ... )
    >>> scaler = StandardScaler()
    >>> X_train = scaler.fit_transform(X_train)
    >>> X_test = scaler.transform(X_test)
    >>> prl = PrototypeRepresentationLearner(n_prototypes=4, max_iter=10)
    >>> prl.fit(X_train, y_train, sensitive_features=sf_train)
    PrototypeRepresentationLearner(max_iter=10, n_prototypes=4)
    >>> X_train_transformed = prl.transform(X_train)
    >>> X_test_transformed = prl.transform(X_test)
    >>> y_hat = prl.predict(X_test)

Note that when used solely as a transformer, the :code:`PrototypeRepresentationLearner` does not
require the target labels to be passed to the :code:`fit` method; they are only
required when the :code:`PrototypeRepresentationLearner` is used as a classifier. In case they are
not provided, the classification error term will not be included in the loss function, and the
:code:`predict` method will raise an exception when called.


.. doctest:: mitigation_preprocessing
    :options:  +NORMALIZE_WHITESPACE

    >>> prl = PrototypeRepresentationLearner(n_prototypes=4, max_iter=10)
    >>> prl.fit(X_train, sensitive_features=sf_train)
    PrototypeRepresentationLearner(max_iter=10, n_prototypes=4)
    >>> X_train_transformed = prl.transform(X_train)
    >>> X_test_transformed = prl.transform(X_test)


.. _optimized_preprocessing:

Optimized Preprocessing
-----------------------

The :class:`OptimizedPreprocessing` algorithm implements the method described in
"Optimized Pre-Processing for Discrimination Prevention" by Calmon et al. :footcite:`calmon2017optimized`.
This algorithm transforms the dataset to achieve demographic parity while minimizing
individual distortions.

The algorithm works by finding an optimal probabilistic transformation that maps
the original data distribution to a new distribution that satisfies fairness
constraints. The optimization problem balances two objectives:

1. **Fairness constraint**: Ensures demographic parity by constraining the difference
   in positive prediction rates between sensitive groups to be within :math:`\epsilon`.

2. **Distortion minimization**: Minimizes the expected individual distortion,
   measured as the expected distance between original and transformed data points.

Mathematically, the algorithm solves:

.. math::

    \min_{P(X',Y',S'|X,Y,S)} \mathbb{E}[d(X, X')]

subject to:

.. math::

    |P(Y'=1|S'=0) - P(Y'=1|S'=1)| \leq \epsilon

where :math:`d(\cdot, \cdot)` is a distance function measuring individual distortion,
and :math:`P(X',Y',S'|X,Y,S)` is the probabilistic transformation.

In the example below, we demonstrate the :code:`OptimizedPreprocessing` on a
synthetic dataset:

.. doctest:: mitigation_preprocessing
    :options:  +NORMALIZE_WHITESPACE

    >>> from fairlearn.preprocessing import OptimizedPreprocessing
    >>> from sklearn.datasets import make_classification
    >>> import numpy as np
    >>> X, y = make_classification(n_samples=100, n_features=4, n_classes=2, random_state=42)
    >>> sensitive_features = np.random.randint(0, 2, size=100)
    >>> op = OptimizedPreprocessing(epsilon=0.05, random_state=42)
    >>> op.fit(X, y, sensitive_features=sensitive_features)
    OptimizedPreprocessing(random_state=42)
    >>> X_transformed = op.transform(X)
    >>> print(f"Original shape: {X.shape}, Transformed shape: {X_transformed.shape}")
    Original shape: (100, 4), Transformed shape: (100, 4)

The :code:`epsilon` parameter controls the fairness-utility trade-off. Smaller values
of :code:`epsilon` enforce stricter fairness constraints but may result in higher
distortion. The algorithm uses constrained optimization to find the optimal
transformation that satisfies the fairness constraint while minimizing distortion.

Note that this preprocessing method requires both the target variable :code:`y` and
sensitive features during fitting, as it needs to learn the joint distribution
:math:`P(X,Y,S)` to construct the optimal transformation.

.. _learning_fair_representations:

Learning Fair Representations
-----------------------------

The :class:`LearningFairRepresentations` algorithm implements the method described in
"Learning Fair Representations" by Zemel et al. :footcite:`pmlr-v28-zemel13`.
This algorithm learns a latent representation that encodes the data well but
obfuscates information about sensitive attributes, achieving demographic parity.

The algorithm learns :math:`k` prototype vectors and a probabilistic mapping from
input data to prototypes. The optimization balances three objectives:

1. **Reconstruction accuracy**: Minimizes the error in reconstructing original data
2. **Prediction accuracy**: Maintains predictive performance (when labels provided)
3. **Fairness constraint**: Ensures demographic parity across sensitive groups

The objective function is:

.. math::

    A_x \cdot L_x + A_y \cdot L_y + A_z \cdot L_z

where :math:`L_x` is reconstruction loss, :math:`L_y` is prediction loss,
and :math:`L_z` is the fairness loss measuring demographic parity violations.

In the example below, we demonstrate the :code:`LearningFairRepresentations` on
the Adult dataset:

.. doctest:: mitigation_preprocessing
    :options:  +NORMALIZE_WHITESPACE

    >>> from fairlearn.preprocessing import LearningFairRepresentations
    >>> from fairlearn.datasets import fetch_adult
    >>> from sklearn.model_selection import train_test_split
    >>> import pandas as pd
    >>> features_to_keep = ["age", "hours-per-week", "capital-gain", "capital-loss"]
    >>> raw_data = fetch_adult().frame
    >>> data, target = (
    ...     raw_data[features_to_keep + ["race"]],
    ...     raw_data["class"] == ">50K",
    ... )
    >>> data = pd.get_dummies(data)
    >>> sensitive_features = data["race_White"]
    >>> X = data[features_to_keep]
    >>> X_train, X_test, y_train, y_test, sf_train, sf_test = train_test_split(
    ...     X, target, sensitive_features, test_size=0.3, random_state=42
    ... )
    >>> lfr = LearningFairRepresentations(k=5, max_iter=50, random_state=42)
    >>> lfr.fit(X_train, y_train, sensitive_features=sf_train)
    LearningFairRepresentations(max_iter=50, random_state=42)
    >>> X_train_transformed = lfr.transform(X_train)
    >>> X_test_transformed = lfr.transform(X_test)
    >>> print(f"Original features: {X_train.shape[1]}, Transformed: {X_train_transformed.shape[1]}")
    Original features: 4, Transformed: 5

The transformed representation consists of probabilities indicating the similarity
of each data point to the learned prototypes. This representation preserves
information needed for prediction while reducing correlation with sensitive attributes.

The algorithm can also be used purely as a transformer (without target labels)
by omitting the :code:`y` parameter during fitting:

.. doctest:: mitigation_preprocessing
    :options:  +NORMALIZE_WHITESPACE

    >>> lfr_unsupervised = LearningFairRepresentations(k=3, max_iter=50, random_state=42)
    >>> lfr_unsupervised.fit(X_train, sensitive_features=sf_train)
    LearningFairRepresentations(k=3, max_iter=50, random_state=42)
    >>> X_transformed_unsupervised = lfr_unsupervised.transform(X_train)
    >>> print(f"Unsupervised transformation shape: {X_transformed_unsupervised.shape}")
    Unsupervised transformation shape: ...

References
----------

.. footbibliography::
