# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

"""Preprocessing tools to help deal with sensitive attributes."""

from ._correlation_remover import CorrelationRemover
from ._prototype_representation_learner import PrototypeRepresentationLearner

__all__ = ["CorrelationRemover", "PrototypeRepresentationLearner"]


# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

"""
The :mod:`fairlearn.preprocessing` module contains algorithms for mitigating
fairness issues in datasets through preprocessing.
"""

from ._calmon_preprocessing import CalmonPreprocessing
from ._lfr_preprocessing import LFR
from ._correlation_remover import CorrelationRemover
from ._disparate_impact_remover import DisparateImpactRemover

__all__ = [
    "CalmonPreprocessing",
    "CorrelationRemover", 
    "DisparateImpactRemover",
    "LFR",
]