# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

"""Preprocessing tools to help deal with sensitive attributes."""

from ._correlation_remover import CorrelationRemover
from ._prototype_representation_learner import PrototypeRepresentationLearner
from ._optimized_preprocessing import OptimizedPreprocessing

__all__ = ["CorrelationRemover", "PrototypeRepresentationLearner", "OptimizedPreprocessing"]
