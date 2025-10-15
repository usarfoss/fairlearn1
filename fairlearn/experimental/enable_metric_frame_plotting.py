# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

"""Enables Metric Frame Plotting.

The API and results of these estimators might change without any deprecation
cycle.

Importing this file imports the standalone functions `plot_metric_frame`
and `plot_metric_frame_with_ci` that visualize metrics and their statistical 
metric errors from MetricFrames.
"""

from ..metrics._plotter import plot_metric_frame  # noqa: F401
from ..metrics._plot_with_ci import plot_metric_frame_with_ci  # noqa: F401
