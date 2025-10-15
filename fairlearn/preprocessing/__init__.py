# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

"""Preprocessing tools to help deal with sensitive attributes."""

from ._correlation_remover import CorrelationRemover
from ._learning_fair_representations import LearningFairRepresentations
from ._optimized_preprocessing import OptimizedPreprocessing
from ._prototype_representation_learner import PrototypeRepresentationLearner

__all__ = ["CorrelationRemover", "LearningFairRepresentations", "OptimizedPreprocessing", "PrototypeRepresentationLearner"]
